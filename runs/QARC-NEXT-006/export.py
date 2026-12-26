"""Export research evidence and plots without copying images, matrices or private input paths."""
import argparse
from collections import Counter
import csv
import gzip
import json
from pathlib import Path
import shutil

import numpy as np

from guard import MODELS, RUN, checked, digest, dump, read

MAPPINGS = ("old_crossfit","independent_standardized","old_crossfit_platt","independent_platt","native","affine")
NAMES = {"vit":"ViT-B/32","rn50":"RN50","siglip":"SigLIP"}


def export(local, repo):
    evidence = repo/"evidence"
    evidence.mkdir(parents=True,exist_ok=True)
    figures = repo/"figures"
    figures.mkdir(exist_ok=True)
    lock = read(repo/"analysis-lock.json")
    for name, stamp in lock["analysis_code_sha256"].items():
        checked(repo/name,stamp)
    files = {"input-audit.json":"input-audit.json","audio-cluster-review.json":"audio-cluster-review.json",
             "design-review.json":"design-review.json","independent-summary-audit.json":"independent-summary-audit.json"}
    new_cells, inferences, runtimes = [], {}, {}
    for model in MODELS:
        checked(local/f"{model}-parameters.json",lock["fit_parameter_sha256"][model])
        files[f"{model}-parameters.json"] = f"{model}-parameters.json"
        for phase in ("smoke","full"):
            files[f"{model}-{phase}/summary.json"] = f"{model}-{phase}-inference.json"
            receipt = read(local/f"{model}-{phase}/summary.json")
            checked(local/f"{model}-{phase}/scores.npz",receipt["scores_sha256"])
            inferences[f"{model}/{phase}"] = {
                "seconds":receipt["elapsed_seconds"], "peak_cuda_allocated_bytes":receipt["peak_cuda_allocated_bytes"],
                "peak_cuda_reserved_bytes":receipt["peak_cuda_reserved_bytes"],
                "score_npz_sha256":receipt["scores_sha256"],
            }
        r = local/"rehearsal"/model
        files[f"rehearsal/{model}/summary.json"] = f"{model}-rehearsal.json"
        files[f"rehearsal/{model}/audits.json"] = f"{model}-independent-solver.json"
        result = read(r/"summary.json")
        if result["problems"] or result["N"] != 3000 or result["independent_enumerations"] < 360:
            raise ValueError(f"Incomplete rehearsal: {model}")
        new_cells.extend(dict(model=model,**cell) for cell in result["cells"])
        runtimes[model] = {k:result[k] for k in ("wall_seconds","eval_units","independent_enumerations")}
        published_rows = {}
        with (evidence/f"{model}-new-rows.jsonl.gz").open("wb") as raw, \
                gzip.GzipFile(filename="",mode="wb",fileobj=raw,mtime=0) as packed:
            for kind in ("independent_standardized","independent_platt"):
                checkpoint = read(r/f"{kind}-checkpoint.json")
                for item in checkpoint["rows"]:
                    path = checked(r/item["file"],item["sha256"])
                    published_rows[path.name] = item["sha256"]
                    with gzip.open(path,"rt",encoding="utf8") as stream:
                        for line in stream:
                            payload = dict(cell=path.name,**json.loads(line))
                            packed.write((json.dumps(payload,separators=(",",":"))+"\n").encode())
        dump(evidence/f"{model}-row-sources.json",published_rows)
    for old, new in files.items():
        shutil.copyfile(local/old,evidence/new)
    with (evidence/"image-cells.csv").open("w",encoding="utf8",newline="") as stream:
        columns = ("model","map","track","k","tau","N","D","K","D_over_N","K_over_N","K_over_D",
                   "D_finite","K_finite","joint_infeasible","conditional_joint_infeasible","numerical_boundary_rows")
        w = csv.DictWriter(stream,columns,lineterminator="\n")
        w.writeheader()
        for r in new_cells:
            line = {k:r[k] for k in columns if k in r}
            line.update(D_over_N=r["D_N"]["rate"],K_over_N=r["K_N"]["rate"],K_over_D=r["K_D"]["rate"],
                        D_finite=r["finite_only"]["denominator"],K_finite=r["finite_only"]["numerator"])
            w.writerow(line)
    dump(evidence/"runtime.json",dict(inference=inferences,rehearsal=runtimes,
                                     independent_summary=read(local/"independent-summary-audit.json")["elapsed_seconds"],
                                     calibration_seconds={model:read(local/f"{model}-parameters.json")["seconds"]
                                                          for model in MODELS},
                                     audio_review_seconds=read(local/"audio-cluster-review.json")["seconds"]))
    plot(figures,new_cells,read(local/"audio-cluster-review.json"))
    dump(evidence/"artifact-index.json", {
        "protocol_sha256":digest(repo/"protocol.json"), "data_access":"validation-fit pixels, old image score archives, developmental audio records, test ID/SHA only",
        "evidence":{p.name:dict(bytes=p.stat().st_size,sha256=digest(p)) for p in sorted(evidence.iterdir())
                    if p.is_file() and p.name!="artifact-index.json"},
        "figures":{p.name:digest(p) for p in sorted(figures.iterdir())},
        "logs":{p.name:digest(p) for p in sorted((repo/"logs").iterdir()) if p.is_file()},
    })
    print("Exported", len(new_cells),"image cells with hash-indexed evidence",flush=True)


def plot(target,cells,audio):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = ["Old clean cross-fit","Independent standard sigmoid","Old cross-fit Platt",
              "Independent Platt","Native sigmoid","Cosine affine"]
    fig, axes = plt.subplots(1,3,figsize=(10.9,4.2),sharey=True,layout="constrained")
    for model, ax in zip(MODELS,axes,strict=True):
        c = {r["map"]:r for r in cells if (r["model"],r["track"],r["k"],r["t"]) == (model,"own",4,1)}
        for idx,name in enumerate(MAPPINGS):
            r = c[name]
            if r["D"]:
                p = 100*r["K_D"]["rate"]
                low,high = 100*np.array(r["K_D"]["wilson95"])
                ax.errorbar(p,idx,xerr=[[max(0.,p-low)],[high-p]],fmt="o",capsize=3,
                            color="#356f92" if idx in (1,3) else "#57606a")
                ax.annotate(f'{r["K"]}/{r["D"]}',(high,idx),xytext=(3,2),textcoords="offset points",fontsize=7)
            else:
                ax.annotate("D=0",(0,idx),fontsize=8)
        ax.set_title(NAMES[model])
        ax.set_xlabel("Hidden events among D (%)")
        ax.set_xlim(-.3,max(5.,max((100*r["K_D"]["wilson95"][1] for r in c.values() if r["D"]),default=0)*1.28))
        ax.grid(axis="x",alpha=.23)
    axes[0].set_yticks(range(len(labels)),labels)
    axes[0].invert_yaxis()
    fig.suptitle("Old 3,000-image rehearsal | own top-4, tau = .20\nDescriptive Wilson reference intervals",fontsize=13)
    for suffix in ("png","pdf"):
        fig.savefig(target/f"old-images-map-forest.{suffix}",dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2,4.2),layout="constrained")
    for j,r in enumerate(c for c in audio["cells"] if c["t"]==1 and c["track"]=="fixed_native"):
        value = 100*r["uploader"]["common_rate_diff"]
        for offset,key,label,color in ((-.11,"clip","Clip","#8b8b8b"),(.11,"uploader","Uploader cluster","#346f91")):
            low,high = 100*np.array(r[key]["difference_common_D"]["ci95"])
            ax.hlines(j+offset,low,high,color=color,lw=2)
            ax.scatter(value,j+offset,c=color,label=label if j==0 else None,zorder=3,s=20)
        ax.set_yticks(range(3),["k=1","k=4","k=8"])
    ax.axvline(0,color="#333333",lw=.8,ls="--")
    ax.set(xlabel="Standardized minus native (% points), common D",
           title="FSD50K development | fixed native query, tau = .20\n95% paired bootstrap intervals, 2,000 draws")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5,-.20), ncol=2)
    ax.grid(axis="x",alpha=.2)
    for ext in ("png","pdf"):
        fig.savefig(target/f"audio-uploader-sensitivity.{ext}",dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    export(p.parse_args().out,RUN)
