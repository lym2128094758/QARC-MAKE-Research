"""Write-once protocol, prior-result anchors and approved asset access for NEXT-008."""
import argparse
from datetime import datetime, UTC
import gzip
from hashlib import file_digest, sha256
import json
from pathlib import Path
import subprocess

RUN=Path(__file__).resolve().parent
P2,P3,P4,P5,P6,P7,P7B=(RUN.parent/f"QARC-NEXT-{s}" for s in ("002","003","004","005","006","007","007B"))
OLD_KEY="independent_standardized-own-k4-tau1.jsonl.gz"
SEED=20261227
RANDOM_SEED=20261226
QUALITIES=(90,50,20)


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    with p.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def check(p,known):
    actual=digest(p)
    if actual!=known:
        raise ValueError(f"Prior artifact SHA-256 mismatch: {p}; got {actual}")
    return p


def dump(p,record):
    tmp=p.with_suffix(p.suffix+".part")
    tmp.write_bytes((json.dumps(record,allow_nan=False,ensure_ascii=False,indent=2)+"\n").encode())
    tmp.replace(p)


def rows(p):
    with gzip.open(p,"rt",encoding="utf8") as f:
        yield from map(json.loads,f)


def save_rows(p,records):
    tmp=p.with_suffix(p.suffix+".part")
    with tmp.open("wb") as f,gzip.GzipFile(filename="",fileobj=f,mode="wb",mtime=0) as z:
        for r in records:
            z.write((json.dumps(r,allow_nan=False,ensure_ascii=False,separators=(",",":"))+"\n").encode())
    tmp.replace(p)


def identity(ids):
    return sha256(("\n".join(ids)+"\n").encode()).hexdigest()


def sources(assets):
    public=assets/"public-rebuild-v1"
    coco=assets/"QARC-NEXT-007B"
    return {
        "old_raw":public/"predictions/vit-full/scores.npz",
        "old_labels":public/"labels.npz",
        "old_hierarchy":public/"papers/bbox_labels_600_hierarchy.json",
        "old_params":P6/"evidence/vit-parameters.json",
        "old_events_base":P6/"evidence/vit-new-rows.jsonl.gz",
        "old_event_summary":P6/"evidence/vit-rehearsal.json",
        "old_mid":P2/"evidence/mid-order.txt",
        "old_manifest":P2/"evidence/cohort-keys.csv",
        "coco_raw":coco/"vit-analysis/scores.npz",
        "coco_params":P7B/"evidence/vit-fit-parameters.json",
        "coco_graph":P7B/"evidence/graph.json",
        "coco_manifest":P7B/"evidence/cohort.jsonl.gz",
        "coco_events_base":P7B/"evidence/vit-per-image.jsonl.gz",
        "coco_event_summary":P7B/"evidence/vit-mechanism-summary.json",
        "coco_annotation":P7B/"evidence/image-annotation-areas.jsonl.gz",
        "coco_inference":P7B/"evidence/vit-analysis-inference.json",
        "jpeg_recipe":P4/"protocol.json",
        "old_jpeg_published_cells":P4/"evidence/jpeg-cells.csv",
        "old_jpeg_published_stats":P4/"evidence/jpeg-eval-full-summary.json",
        "clip_recipe":P6/"protocol.json",
    }


def coco_manifest(s):
    result=[r for r in rows(s["coco_manifest"]) if r["role"]=="analysis"]
    if (len(result)!=3998 or len({r["id"] for r in result})!=3998 or
            len({r["sha256"] for r in result})!=3998 or any(r["source"]!="COCO 2017 val" for r in result)):
        raise ValueError("Wrong COCO-Stuff analysis cohort")
    return result


def gate(assets):
    lock=read(RUN/"protocol.json")
    paths=sources(assets)
    for key,value in paths.items():
        check(value,lock["inputs_sha256"][key])
    return lock,paths


def freeze(assets,out):
    target=RUN/"protocol.json"
    if target.exists() or (out/"protocol.json").exists():
        raise FileExistsError("Freeze is write once")
    p=sources(assets)
    original=read(P2/"evidence/verification.json")["local_artifacts"]
    n6=read(P6/"evidence/artifact-index.json")["evidence"]
    n7b="evidence/"
    b=read(P7B/"evidence/artifact-index.json")["artifacts"]
    calibration_lock=read(P6/"protocol.json")
    receipt=read(p["coco_inference"])
    authorities={
        "old_raw":original["predictions/vit-full/scores.npz"]["sha256"],
        "old_labels":original["labels.npz"]["sha256"],
        "old_hierarchy":calibration_lock["input_sha256"]["hierarchy"],
        "old_params":n6["vit-parameters.json"]["sha256"],
        "old_events_base":n6["vit-new-rows.jsonl.gz"]["sha256"],
        "old_event_summary":n6["vit-rehearsal.json"]["sha256"],
        "old_mid":calibration_lock["input_sha256"]["mid_order"],
        "old_manifest":calibration_lock["input_sha256"]["old_manifest"],
        "coco_raw":receipt["scores_sha256"],
        "coco_params":b[n7b+p["coco_params"].name]["sha256"],
        "coco_graph":b[n7b+p["coco_graph"].name]["sha256"],
        "coco_manifest":b[n7b+p["coco_manifest"].name]["sha256"],
        "coco_events_base":b[n7b+p["coco_events_base"].name]["sha256"],
        "coco_event_summary":b[n7b+p["coco_event_summary"].name]["sha256"],
        "coco_annotation":b[n7b+p["coco_annotation"].name]["sha256"],
        "coco_inference":b[n7b+p["coco_inference"].name]["sha256"],
    }
    for key,value in authorities.items():
        check(p[key],value)
    recipe=read(p["jpeg_recipe"])["jpeg"]
    if recipe["args"]!={"subsampling":2,"optimize":False,"progressive":False} or recipe["qualities"]!=list(QUALITIES):
        raise ValueError("Historical quality lock differs")
    f=dict(task="QARC-NEXT-008",scope="exploratory old reconstructed Open Images validation and COCO-Stuff only",
           formal_next007_policy="only the two published per-image records are read for static handoff counts; no access to test assets, scores, labels or solver",
           configured=dict(model="ViT-B/32",map="independent_fit_pooled_cosine_population_std_then_sigmoid",
                           query="own top-4, ascending stable ID breaks ties",epsilon=".10",tau=".20",delta_l0=1),
           axes=dict(old=[3000,601],coco=[3998,174],coco_id_sha256=identity([r["id"] for r in coco_manifest(p)]),
                     old_clip_precision="archived NEXT-002 CLIP CUDA mixed precision; no rescoring",
                     coco_clip_precision="NEXT-007B FP32, TF32 off, original pinned engine"),
           m5=dict(expected_events=dict(old=134,coco=91),budgets=[1,0],withdrawn="background clipped tau box",
                   strategy=["exact","lowest","violation","random"],
                   tie=["removed count","retained edit count","displayed L1 on score lattice","stable removed IDs","stable edited IDs"],
                   random_repeats=50,random_seed=RANDOM_SEED,
                   random_order="hash seed + dataset + image ID and shared 50 permutations across budgets",
                   known="Open Images explicit known positives and negatives; COCO direct mask positives and separately ancestor-implied; no F1 on misaligned or sparse known labels"),
           m6=dict(pillow="13.0.0",libjpeg_turbo="3.2.0",options=recipe["args"],qualities=list(QUALITIES),
                   track=["fixed_clean","own"],priority="Q20 fixed_clean versus archived clean",
                   clean_smoke="first 16 by NEXT-007B frozen manifest order; 1e-4 cosine, same top-4",
                   full_audit="independent direct propagation for every anomaly or event transition and >=30 stable hash selected images per changed condition/track",
                   local_only="verified original and reencoded JPEG media stay local or transient; hashes retained",
                   failed_media="record each image and quality, exclude only from paired resolved support and report allocated denominators"),
           intervals=dict(bootstrap_seed=SEED,draws=2000,cluster="original ImageID; random 50 averaged within ImageID",
                          method="paired percentile; Wilson reference separately; exploratory no confirmatory inference"),
           primary_freeze="4088495437b2a3519041ccbfa065a00de329d30e",
           source_head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=RUN,text=True).strip(),
           frozen_utc=datetime.now(UTC).isoformat(),
           code_sha256={x:digest(RUN/x) for x in ("protocol.py","m6_score.py","analysis.py","withdrawal.py")},
           prior_executor_sha256={str(x.relative_to(RUN.parent)).replace("\\","/"):digest(x)
                                 for x in (P3/"diagnose.py",P3/"repair.py",P6/"infer.py",P6/"statistics006.py",
                                           P6/"reference006.py",P7B/"solve.py")},
           inputs_sha256={key:digest(value) for key,value in p.items()})
    raw=(json.dumps(f,ensure_ascii=False,allow_nan=False,indent=2)+"\n").encode()
    out.mkdir(parents=True,exist_ok=True)
    for p in (target,out/"protocol.json"):
        with p.open("xb") as writer:
            writer.write(raw)
    print(f"Protocol frozen: {digest(target)}",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    freeze(a.assets,a.out)
