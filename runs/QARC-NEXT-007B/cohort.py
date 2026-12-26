"""Freeze an official-validation cohort by verified bytes and cross-source image hashes."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

from acquire import hash_file, output_json

RUN = Path(__file__).resolve().parent
P2, P5 = (RUN.parent/f"QARC-NEXT-{i:03d}" for i in (2,5))
sys.path.insert(0,str(P5))
from holdout import image_fingerprints

SEED = "QARC-NEXT-007B-cocostuff-v1-20261226"


def order_key(iid):
    return sha256(f"{SEED}:{iid}".encode()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def manifest(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def stable_jsonl(path,records):
    with path.open("wb") as f, gzip.GzipFile(filename="",mode="wb",mtime=0,fileobj=f) as z:
        for row in records:
            z.write((json.dumps(row,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode())


def old_hashes(assets, out, workers):
    source = P2/"evidence/cohort-keys.csv"
    locked = read(P5/"protocol.json")["input_sha256"]["exploration_ids"]
    if hash_file(source) != locked:
        raise ValueError("Changed original Open Images manifest")
    old, target = manifest(source), out/"old-fingerprints.json"
    started=time.perf_counter()
    if target.exists():
        saved=read(target)
        if saved["source_sha256"] != locked or len(saved["rows"])!=3000:
            raise ValueError("Stale Open Images fingerprint cache")
        return saved["rows"]

    def fingerprint(r):
        iid=r["ImageID"]
        path=assets/"public-rebuild-v1/images"/f"{iid}.jpg"
        if hash_file(path)!=r["sha256"]:
            raise ValueError(f"Existing old exploration image changed: {iid}")
        with Image.open(path) as image:
            ph,dh=image_fingerprints(image)
        return dict(id=iid,sha256=r["sha256"],ph=ph,dh=dh,cohort="open_images_old")

    with ThreadPoolExecutor(workers) as pool:
        saved=list(pool.map(fingerprint,old))
    output_json(target,dict(rows=saved,source_sha256=locked,wall_seconds=time.perf_counter()-started))
    print("Fingerprint coverage: 3000 old Open Images images from the authorized validation cohort",flush=True)
    return saved


def locked_refs(assets,out,workers):
    references=old_hashes(assets,out,workers)
    for split,role in (("validation","open_images_fit"),("test","open_images_test")):
        path=P5/f"evidence/holdout-full-{split}-manifest.csv"
        # In the test manifest only identity/dedup fields are projected. No
        # test pixel paths, labels, model scores or per-sample outcomes are opened.
        only=[dict(id=r["id"],sha256=r["sha256"],ph=int(r["phash"]),dh=int(r["dhash"]),cohort=role)
              for r in manifest(path)]
        if len(only)!=(1000 if split=="validation" else 3000):
            raise ValueError(f"Wrong prior Open Images split manifest: {split}")
        references+=only
    if len({r["sha256"] for r in references}) != 7000 or len({r["id"] for r in references}) != 7000:
        raise ValueError("Prior Open Images sources overlap")
    return references


def check_inputs(out, graph, workers):
    photo=read(out/"acquisition-jpg.json")
    masks=read(out/"acquisition-png.json")
    meta=read(out/"acquisition-meta.json")
    photos={r["file"].split(".")[0]:r for r in photo["members"]}
    annotation={r["file"].split(".")[0]:r for r in masks["members"]}
    metadata_path=out/"media/meta/instances_val2017.json"
    if hash_file(metadata_path)!=meta["members"][0]["sha256"]:
        raise ValueError("Changed COCO validation metadata file")
    doc=read(metadata_path)
    ids={f"{r['id']:012d}":r for r in doc["images"]}
    licenses={r["id"]:dict(name=r["name"],url=r["url"]) for r in doc["licenses"]}
    del doc
    if len(ids)!=5000 or set(ids)!=set(photos) or set(ids)!=set(annotation):
        raise ValueError("Official image, segmentation mask and COCO validation ID sets differ")
    forbidden=set(graph["unannotated_thing_ids"])
    names={int(i):name for i,name in graph["annotations_all_labels"].items()}

    def decode(iid):
        meta=ids[iid]
        jpg,png=(out/"media"/kind/record[iid]["file"] for kind,record in (("jpg",photos),("png",annotation)))
        try:
            if (hash_file(jpg)!=photos[iid]["sha256"] or hash_file(png)!=annotation[iid]["sha256"] or
                    meta["file_name"]!=jpg.name):
                raise ValueError("Media hash or ID does not match certified archive member")
            with Image.open(jpg) as photo:
                photo_size=photo.size
                if photo.format!="JPEG":
                    raise ValueError("Official image is not a JPEG")
                ph,dh=image_fingerprints(photo)
            with Image.open(png) as mask:
                if mask.format!="PNG" or mask.mode not in {"P","L"}:
                    raise ValueError(f"Mask must be an indexed PNG: {mask.format}/{mask.mode}")
                pixels=np.asarray(mask)
                if (photo_size!=mask.size or photo_size!=(meta["width"],meta["height"]) or
                        pixels.ndim!=2 or pixels.dtype!=np.uint8):
                    raise ValueError("COCO metadata, JPEG and PNG spatial axes differ")
                counts=np.bincount(pixels.ravel(),minlength=256)
            if counts[182:255].any():
                raise ValueError("Mask contains out-of-range class byte")
            area={str(i):int(counts[i-1]) for i in names if i and counts[i-1]}
            if forbidden & {int(k) for k in area}:
                raise ValueError("Mask contains a publisher unannotated thing placeholder")
            if not area:
                raise ValueError("Fully void annotation mask")
            return dict(id=iid,source="COCO 2017 val",sha256=photos[iid]["sha256"],
                        mask_sha256=annotation[iid]["sha256"],photo_bytes=photos[iid]["bytes"],
                        license=meta["license"],width=photo_size[0],height=photo_size[1],
                        ph=ph,dh=dh,void_pixels=int(counts[255]),area=area),None
        except (OSError,ValueError) as exc:
            return None,dict(id=iid,reason=str(exc),status="media_or_annotation_unresolved")

    with ThreadPoolExecutor(workers) as pool:
        validated=list(pool.map(decode,sorted(ids)))
    return [r for r,_ in validated if r],[e for _,e in validated if e], licenses


def groups(photos,external):
    rows=photos+external
    n=len(photos)
    ph=np.asarray([r["ph"] for r in rows],dtype=np.uint64)
    dh=np.asarray([r["dh"] for r in rows],dtype=np.uint64)
    parents=list(range(len(rows)))

    def root(i):
        while i!=parents[i]:
            parents[i]=parents[parents[i]]
            i=parents[i]
        return i

    def union(a,b):
        parents[root(b)]=root(a)

    exact_index=defaultdict(list)
    for j,r in enumerate(rows):
        exact_index[r["sha256"]].append(j)
    matched=[]
    comparisons=0
    for i,r in enumerate(photos):
        # All other COCO rows after i and every available permitted Open Images fingerprint.
        tail=np.flatnonzero(np.bitwise_count(ph[i+1:]^ph[i])<=6)+i+1
        near={int(j) for j in tail if int(dh[j]^dh[i]).bit_count()<=10}
        same={j for j in exact_index[r["sha256"]] if j>i}
        comparisons+=len(rows)-i-1
        for j in sorted(near|same):
            witness=rows[j]
            union(i,j)
            matched.append(dict(id=r["id"],other_id=witness["id"],other_cohort=witness.get("cohort","COCO"),
                                exact=j in same,ph_distance=int(ph[j]^ph[i]).bit_count(),
                                dh_distance=int(dh[j]^dh[i]).bit_count()))
    contaminated={root(j) for j in range(n,len(rows))}
    clusters=defaultdict(list)
    for i,r in enumerate(photos):
        clusters[root(i)].append(r)
    accepted=[]
    excluded=[]
    for key,group in clusters.items():
        members=sorted((r["id"] for r in group),key=order_key)
        if key in contaminated:
            excluded.extend(dict(id=i,reason="cross_source_exact_or_joint_near_hash_group",
                                 group=members) for i in members)
            continue
        keep=members[0]
        chosen=next(r for r in group if r["id"]==keep)
        accepted.append(dict(chosen,group=keep))
        excluded.extend(dict(id=f,reason="same_source_exact_or_joint_near_hash_group",group=members)
                        for f in members[1:])
    accepted.sort(key=lambda r:order_key(r["id"]))
    return accepted,excluded,matched,comparisons


def run(assets,out,stage,workers):
    started=time.perf_counter()
    if stage=="references":
        locked_refs(assets,out,workers)
        return
    refs=locked_refs(assets,out,workers)
    graph_path=RUN/"evidence/graph.json"
    graph=read(graph_path)
    photos,invalid,licenses=check_inputs(out,graph,workers)
    accepted,duplicates,matches,comparisons=groups(photos,refs)
    if len(accepted)<=1000:
        raise ValueError("No independent analysis cohort after frozen dedup")
    fit,analysis=accepted[:1000],accepted[1000:]
    published=[dict(r,role=role) for role,rows in (("fit",fit),("analysis",analysis)) for r in rows]
    essential=[{k:r[k] for k in ("id","role","group","source","sha256","mask_sha256","photo_bytes","license")}
               for r in published]
    stable_jsonl(RUN/"evidence/cohort.jsonl.gz",essential)
    stable_jsonl(out/"masks-by-image.jsonl.gz",published)
    output_json(RUN/"evidence/dedup-and-failures.json",dict(invalid=invalid,excluded=duplicates,candidates=matches))
    def report(rows):
        labels=Counter(k for r in rows for k in r["area"])
        void=sum(r["void_pixels"] for r in rows)
        total=sum(r["width"]*r["height"] for r in rows)
        return dict(images=len(rows),present_labels=len(labels),observed_image_label_pairs=sum(labels.values()),
                    labels_present_image_frequency=dict(sorted(labels.items(),key=lambda p:int(p[0]))),
                    total_pixels=total,void_pixels=void,void_fraction=void/total,
                    licenses=Counter(r["license"] for r in rows))
    receipt=dict(
        source_population=5000,valid_annotated_images=len(photos),excluded_media_or_annotation=len(invalid),
        excluded_duplicates=len(duplicates),same_source_representative_selection="min fixed SHA-256 ordering by ID",
        seed=SEED,split=dict(fit=report(fit),analysis=report(analysis),retained=report(accepted)),
        cohort_sha256=hash_file(RUN/"evidence/cohort.jsonl.gz"),
        masks_by_image_sha256=hash_file(out/"masks-by-image.jsonl.gz"),
        prior_source_counts=Counter(r["cohort"] for r in refs),pair_hash_comparisons=comparisons,
        namespace_note="COCO numeric IDs and Open Images hex IDs are source-specific.",
        exact_cross_source=sum(r["exact"] and r["other_cohort"]!="COCO" for r in matches),
        near_pairs=Counter(r["other_cohort"] for r in matches),
        official_test_access="Previously released identity and dedup fingerprints only.",
        coverage_note="Perceptual hash filter does not exclude all crops, transformations or pretraining overlap.",
        license_mapping=licenses,graph_sha256=hash_file(graph_path),
        acquisition_sha256={k:hash_file(out/f"acquisition-{k}.json") for k in ("jpg","png","meta")},
        wall_seconds=time.perf_counter()-started)
    output_json(RUN/"evidence/cohort-summary.json",receipt)
    print(f"Official val: fit {len(fit)}, analysis {len(analysis)}, invalid {len(invalid)}, duplicate exclusions {len(duplicates)}",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--stage",choices=("references","all"),default="all")
    p.add_argument("--workers",type=int,default=6)
    a=p.parse_args()
    run(a.assets,a.out,a.stage,a.workers)
