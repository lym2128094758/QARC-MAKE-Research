"""Publish verifiable external-validation records without the source media or full score matrices."""
import argparse
import csv
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import shutil
import sys

import numpy as np

from acquire import CATALOG, hash_file, output_json
from score import checked, locked_inputs, read

RUN=Path(__file__).resolve().parent
P2,P3,P6=(RUN.parent/f"QARC-NEXT-{i:03d}" for i in (2,3,6))
sys.path.insert(0,str(P6))
from reference006 import contingency, reconstruct
from statistics006 import counts


def old_bridge(assets):
    p=assets/"public-rebuild-v1"
    checked_original=read(P2/"evidence/verification.json")["local_artifacts"]
    equality=read(P3/"evidence/siglip-full-summary.json")
    model_files={
        m:(p/f"predictions/{m}-full/scores.npz",checked_original[f"predictions/{m}-full/scores.npz"]["sha256"])
        for m in ("vit","rn50")
    }
    model_files["siglip"]=(assets/"QARC-NEXT-003/siglip-full/scores.npz",equality["npz_sha256"])
    with (P2/"evidence/cohort-keys.csv").open(encoding="utf8",newline="") as f:
        original=sorted(r["ImageID"] for r in csv.DictReader(f))
    mid_file=P2/"evidence/mid-order.txt"
    mids=mid_file.read_text(encoding="utf8").splitlines()
    result={}
    for m,(path,digest) in model_files.items():
        with np.load(checked(path,digest),allow_pickle=False) as f:
            if f["ids"].tolist()!=original or f["mids"].tolist()!=mids or f["scores"].shape!=(3000,601):
                raise ValueError("Old public reconstruction axes do not match archival keys")
            result[m]=dict(shape=list(f["scores"].shape),sha256=digest,
                           finite=bool(np.isfinite(f["scores"]).all()),dtype=str(f["scores"].dtype))
    return dict(scope="public reconstruction, not original historical frozen inputs",
                models=result,old_manifest_sha256=hash_file(P2/"evidence/cohort-keys.csv"),
                mid_order_sha256=hash_file(mid_file),source_labels="Open Images public V4 601-MID axis",
                historical_frozen_missing=["frozen selected_3000.csv and ordered download receipt",
                                           "historical frozen ViT and RN50 clean score NPZ",
                                           "human annotation and calibration sidecars; raw M4/M5/M6 and L1 receipts"])


def label_export(local,evidence,protocol,graph):
    raw=checked(local/"masks-by-image.jsonl.gz",protocol["annotation_aggregates_sha256"])
    node={r["id"]:r for r in graph["nodes"]}
    parents={node[e["child"]]["label_id"]:e["parent"] for e in graph["edges"]}
    receipts=Counter()
    sources=evidence/"image-annotation-areas.jsonl.gz"
    with gzip.open(raw,"rt",encoding="utf8") as f,sources.open("wb") as write, \
            gzip.GzipFile(filename="",mode="wb",fileobj=write,mtime=0) as z:
        for line in f:
            row=json.loads(line)
            observed=[int(i) for i in row["area"]]
            inferred=sorted({parents[i] for i in observed if i in parents})
            distilled=dict(id=row["id"],role=row["role"],license=row["license"],
                           size=[row["width"],row["height"]],void_pixels=row["void_pixels"],
                           void_fraction=row["void_pixels"]/(row["width"]*row["height"]),
                           direct_present_area=row["area"],ancestor_implied_present=inferred,
                           absence_semantics="not observed, not explicit negative")
            z.write((json.dumps(distilled,separators=(",",":"),allow_nan=False)+"\n").encode())
            receipts[row["role"]]+=1
    if dict(receipts)!=protocol["counts"]:
        raise ValueError("Annotation receipts differ from frozen sample")


def verify_results(path,summary,assigned):
    expected=set(assigned)
    groups=defaultdict(dict)
    rows_observed=0
    with gzip.open(path,"rt",encoding="utf8") as f:
        for line in f:
            r=json.loads(line)
            i=r["id"]
            key=(r["mapping"],r["k"],r["t"])
            if (i not in expected or i!=r["legacy"]["id"] or r["q"]!=r["legacy"]["q"] or
                    i in groups[key] or len(r["q"])!=r["k"] or len(set(r["q"]))!=len(r["q"])):
                raise ValueError("Per-image record missing, duplicated or unpaired")
            if r["oracle_checked"] and not ("enumerated_feasible_subset_masks" in r):
                raise ValueError("Main exact checker lacks the original subset trace")
            groups[key][i]=r
            rows_observed+=1
    for cell in summary["cells"]:
        key=(cell["mapping"],cell["k"],cell["t"])
        g=groups[key]
        if set(g)!=expected:
            raise ValueError("Incomplete per-cell analysis cohort")
        new=[g[i] for i in assigned]
        old=[r["legacy"] for r in new]
        for source,name in ((new,"corrected"),(old,"old_tau_capped")):
            norm=counts(source)
            independent=reconstruct(source)
            if norm!=cell[name] or any(norm[k]!=v for k,v in independent.items()):
                raise ValueError(f"Recomputed margins differ in {key}/{name}")
        paired=contingency(new,old)
        if any(v!=cell["paired_corrected_minus_old"][k] for k,v in paired.items()):
            raise ValueError(f"Recomputed paired transitions differ in {key}")
        if sum(r["oracle_checked"] for r in new)*32!=cell["full_joint_subsets_checked"]:
            raise ValueError("Main exact subset count differs")
    return rows_observed


def plot(evidence,rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes=plt.subplots(1,2,figsize=(10.5,4.1),sharey=True,layout="constrained")
    labels=[]
    for j,(model,summary) in enumerate(rows.items()):
        for k,mode in enumerate(("standardized","native")):
            r=next(x for x in summary["cells"] if (x["mapping"],x["k"],x["t"])==(mode,4,1))
            y=j*2+k
            labels.append(f"{'ViT-B/32' if model=='vit' else 'RN50'} · {mode}")
            for ax,tag,caption in ((axes[0],"corrected","Corrected edit domain"),
                                   (axes[1],"old_tau_capped","Legacy tau-capped edits")):
                rate=r[tag]["K_D"]
                if rate["rate"] is None:
                    ax.annotate("D=0",(0,y),va="center")
                    continue
                p=100*rate["rate"]
                lo,hi=100*np.array(rate["wilson95"])
                ax.errorbar(p,y,xerr=[[max(0,p-lo)],[hi-p]],fmt="o",capsize=3,color="#276a8c")
                ax.annotate(f"{rate['numerator']}/{rate['denominator']}",(hi,y),
                            xytext=(5,0),textcoords="offset points",va="center",fontsize=8)
                ax.set_title(caption)
    right=max([0.4]+[100*z["K_D"]["wilson95"][1] for s in rows.values() for c in s["cells"]
                      if (c["k"],c["t"])==(4,1) for z in (c["corrected"],c["old_tau_capped"]) if z["K_D"]["wilson95"]])
    for ax in axes:
        ax.grid(axis="x",alpha=.24)
        ax.set_xlim(-right*.04,right*1.40)
        ax.set_xlabel("K/D (%)")
    axes[0].set_yticks(range(len(labels)),labels)
    axes[0].invert_yaxis()
    fig.suptitle("COCO-Stuff official validation subsets · top-4, tau=.20\nDescriptive Wilson reference intervals",fontsize=12)
    for fmt in ("png","pdf"):
        fig.savefig(evidence/f"coco-real-dataset.{fmt}",dpi=180)
    plt.close(fig)


def main(assets,local):
    protocol,graph,cohort=locked_inputs()
    evidence=RUN/"evidence"
    figures=RUN/"figures"
    figures.mkdir(exist_ok=True)
    label_export(local,evidence,protocol,graph)
    output_json(evidence/"open-images-bridge.json",old_bridge(assets))
    receipts={}
    for k,entry in CATALOG.items():
        asset=checked(local/f"acquisition-{k}.json",protocol["input_acquisition_sha256"][k])
        raw=read(asset)
        receipts[k]={key:value for key,value in raw.items() if key!="members"}
        receipts[k]["member_inventory_sha256"]=hash_file(asset)
        receipts[k]["member_entries"]=len(raw["members"])
        receipts[k]["captured_ranges"]=len(raw["ranges"])
        receipts[k]["http_bytes_selected"]=sum(r["interval"][1]-r["interval"][0] for r in raw["ranges"])
        complete=local/"source"/entry[1]
        if complete.is_file() and complete.stat().st_size==entry[2]:
            receipts[k]["parallel_full_archive_sha256"]=hash_file(complete)
    output_json(evidence/"source-receipts.json",receipts)
    selected=[r["id"] for r in cohort if r["role"]=="analysis"]
    all_models={}
    for m in ("vit","rn50"):
        params=local/f"{m}-fit/parameters.json"
        score=local/f"{m}-analysis/summary.json"
        mechanism=local/f"{m}-mechanism"
        result=read(mechanism/"summary.json")
        if result["analysis_scores_sha256"]!=read(score)["scores_sha256"]:
            raise ValueError("Wrong score SHA in per-image mechanism evidence")
        records=checked(mechanism/"rows.jsonl.gz",result["rows_sha256"])
        n=verify_results(records,result,selected)
        for path,name in ((params,"fit-parameters.json"),(score,"analysis-inference.json"),
                          (local/f"{m}-fit/summary.json","fit-inference.json"),
                          (mechanism/"summary.json","mechanism-summary.json"),
                          (records,"per-image.jsonl.gz"),(mechanism/"counterexamples.json","real-counterexamples.json"),
                          (mechanism/"runtime-first100.json","runtime-first100.json")):
            shutil.copyfile(path,evidence/f"{m}-{name}")
        result["raw_rows_recomputed"]=n
        all_models[m]=result
    with (evidence/"cells.csv").open("w",encoding="utf8",newline="") as f:
        names=("model","mapping","k","tau","semantics","N","D","K","D_over_N","K_over_N","K_over_D",
               "finite_K","finite_D","joint_infeasible","conditional_joint_infeasible","numerical_unresolved")
        writer=csv.DictWriter(f,fieldnames=names,lineterminator="\n")
        writer.writeheader()
        for m,result in all_models.items():
            for c in result["cells"]:
                for semantics in ("corrected","old_tau_capped"):
                    r=c[semantics]
                    writer.writerow(dict(model=m,mapping=c["mapping"],k=c["k"],tau=c["tau"],semantics=semantics,
                                         N=r["N"],D=r["D"],K=r["K"],D_over_N=r["D_N"]["rate"],K_over_N=r["K_N"]["rate"],
                                         K_over_D=r["K_D"]["rate"],finite_K=r["finite_only"]["numerator"],
                                         finite_D=r["finite_only"]["denominator"],joint_infeasible=r["joint_infeasible"],
                                         conditional_joint_infeasible=r["conditional_joint_infeasible"],
                                         numerical_unresolved=r["statuses"].get("numerical_unresolved",0)))
    plot(figures,all_models)
    output_json(evidence/"release-verification.json",dict(
        analysis_images=len(selected),models={m:dict(per_image_rows=s["raw_rows_recomputed"],
            result_cells=len(s["cells"]),verified_full_subsets=sum(c["full_joint_subsets_checked"] for c in s["cells"]))
             for m,s in all_models.items()},
        official_test_pixels_labels_or_scores_read=False, official_test_identity_dedup_only=True,phase_scope="second independent visual data, not another semantic domain or formal Open Images evaluation"))
    output_json(evidence/"artifact-index.json",dict(
        protocol_sha256=hash_file(RUN/"protocol.json"),
        artifacts={p.relative_to(RUN).as_posix():dict(bytes=p.stat().st_size,sha256=hash_file(p))
                   for sub in ("evidence","figures","logs") for p in sorted((RUN/sub).iterdir())
                   if p.is_file() and p.name not in ("artifact-index.json","release.log")}))
    print("Verified released rows, independent subtree masks, both semantics, and historical 3000x601 bridges.",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    main(a.assets,a.out)
