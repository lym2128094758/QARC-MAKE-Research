"""Recheck the new caught duplicates and published labels from accepted image bytes."""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path

import numpy as np
from PIL import Image

from shared import P2,checked,digest,dump,read_csv
from holdout import image_fingerprints


def run(data,assets):
    cohort=P2/"evidence/cohort-keys.csv"
    checked(cohort,"exploration_ids")
    root=assets/"holdout-full"
    previous=[dict(id=r["ImageID"],sha256=r["sha256"],file=data/"images"/f"{r['ImageID']}.jpg",split="exploration") for r in read_csv(cohort)]
    new=[]
    label_audits={}
    mids=set((P2/"evidence/mid-order.txt").read_text(encoding="utf8").splitlines())
    for split,annotation,target in (
        ("test",assets/"input/test-annotations-human-imagelabels-boxable.csv",3000),
        ("validation",data/"papers/validation-annotations-human-imagelabels-boxable.csv",1000)):
        rows=read_csv(root/f"{split}-manifest.csv")
        ids={r["id"] for r in rows}
        if len(ids)!=target or len(rows)!=target or any(r["status"]!="verified_unscored" for r in rows):
            raise ValueError("unexpected finalized holdout cardinality or status")
        cells=defaultdict(set)
        with annotation.open(encoding="utf-8-sig",newline="") as stream:
            for r in csv.DictReader(stream):
                if r["ImageID"] in ids and r["LabelName"] in mids:
                    cells[r["ImageID"],r["LabelName"]].add(r["Confidence"])
        counts=Counter((i,next(iter(v))) for (i,_),v in cells.items() if len(v)==1)
        conflicts=sum(len(v)>1 for v in cells.values())
        if conflicts or any((int(r["pos"]),int(r["neg"]))!=(counts[r["id"],"1"],counts[r["id"],"0"]) for r in rows):
            raise ValueError("holdout manifest labels disagree with unique explicit annotations")
        label_audits[split]=dict(known_cells=len(cells),positive_cells=sum(x=={"1"} for x in cells.values()),
                               negative_cells=sum(x=={"0"} for x in cells.values()),conflicts=conflicts,
                               annotation_sha256=digest(annotation))
        new.extend(dict(r,file=root/split/f"{r['id']}.jpg",split=split) for r in rows)

    def acquire(row):
        if digest(row["file"])!=row["sha256"]:
            raise ValueError(f"changed picture {row['id']}")
        with Image.open(row["file"]) as image:
            ph,dh=image_fingerprints(image)
        if "phash" in row and (int(row["phash"]),int(row["dhash"]))!=(ph,dh):
            raise ValueError(f"changed hash encoding {row['id']}")
        return ph,dh

    with ThreadPoolExecutor(max_workers=14) as pool:
        computed=np.array(list(pool.map(acquire,previous+new)),dtype=np.uint64)
    ph,dh=computed.T
    old_ids={r["id"] for r in previous}
    old_bytes={r["sha256"] for r in previous}
    new_ids=set(r["id"] for r in new)
    new_bytes=set(r["sha256"] for r in new)
    if old_ids.intersection(new_ids) or old_bytes.intersection(new_bytes) or len(new_ids)!=len(new_bytes) or len(new_ids)!=len(new):
        raise ArithmeticError("audited holdout contains a forbidden exact duplicate")
    n=len(previous)
    scanned=0
    for i in range(n,len(computed)):
        close=np.flatnonzero(np.bitwise_count(ph[:i]^ph[i])<=6)
        if np.any(np.bitwise_count(dh[close]^dh[i])<=10):
            raise ArithmeticError(f"forbidden near hash among accepted candidates: {new[i-n]['id']}")
        scanned+=i
    dump(root/"independent-audit.json",dict(original_images=len(previous),new_images=len(new),exact_conflicts=0,
             near_hash_conflicts=0,pair_comparisons=scanned,labels=label_audits,models_run_on_holdout=0))
    print(f"Rechecked {len(previous)+len(new)} files, {scanned:,} relevant image pairs, and explicit-label counts",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,required=True);p.add_argument("--assets",type=Path,required=True)
    a=p.parse_args();run(a.data,a.assets)
