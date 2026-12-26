"""Export compact evidence and render figures from the measured outcomes."""
import argparse
import csv
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import RUN,digest,dump,read_rows


MODELS={"vit":"ViT-B/32","rn50":"RN50","siglip":"SigLIP"}
MAPS={"crossfit":"Clean cross-fit","native":"Native sigmoid","affine":"Affine cosine","platt":"Held-out Platt"}
COLORS=["#176785","#966438","#527a5c","#87548d"]


def save(fig,out,name):
    for kind in ("png","pdf"):
        fig.savefig(out/f"{name}.{kind}",dpi=165,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def calibration_plot(cells,out):
    groups={(r["model"],r["mapping"],r["t"]):r for r in cells if r["track"]=="fixed_vit"}
    fig,ax=plt.subplots(2,3,figsize=(12.5,7))
    for j,(model,label) in enumerate(MODELS.items()):
        for i,(metric,title) in enumerate((("D_over_N","Singleton eligibility (D/N)"),("inclusive","Hidden exposure (K/D)"))):
            chart=ax[i,j]
            for k,(name,mapping) in enumerate(MAPS.items()):
                refs=[groups[model,name,t] for t in (0,1,2)]
                if i==0:
                    chart.plot([.15,.20,.30],[r[metric]["rate"]*100 for r in refs],marker="o",
                               label=mapping,color=COLORS[k],alpha=.93)
                else:
                    z=np.array([r[metric]["rate"]*100 if r[metric]["rate"] is not None else np.nan for r in refs])
                    bounds=np.array([r[metric]["wilson95"] or [np.nan,np.nan] for r in refs])*100
                    chart.errorbar(np.array([.15,.20,.30])+(k-1.5)*.003,z,
                                   yerr=[np.maximum(0,z-bounds[:,0]),np.maximum(0,bounds[:,1]-z)],
                                   fmt="o-",color=COLORS[k],markersize=4,capsize=2)
            chart.grid(axis="y",color="#e7ebed")
            chart.set_xticks([.15,.20,.30],[".15",".20",".30"])
            if i==0:
                chart.set_ylim(-2,103)
            else:
                upper=max((groups[model,m,t][metric]["wilson95"] or [0,0])[1]*100
                          for m in MAPS for t in range(3))
                chart.set_ylim(-upper*.035,upper*1.12)
            if i==0: chart.set_title(label,loc="left",fontweight="bold")
            if i==1: chart.set_xlabel("Background budget τ")
            if j==0: chart.set_ylabel(title+" (%)")
    handles,labels=ax[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="upper center",bbox_to_anchor=(.5,.93),ncol=4,frameon=False)
    fig.suptitle("Calibration changes eligibility and hidden exposure at fixed queries",fontweight="bold",fontsize=15)
    fig.text(.10,.025,"All cells use 3,000 images and fixed ViT-clean top-4. Bottom y-scales differ by model. Whiskers: Wilson 95% among D.",fontsize=9)
    fig.subplots_adjust(top=.82,bottom=.13,hspace=.38,wspace=.22)
    save(fig,out,"calibration-fixed-queries")


def jpeg_plot(cells,out):
    lookup={(r["model"],r["track"],r["t"],r["quality"]):r for r in cells}
    fig,ax=plt.subplots(2,3,figsize=(12.3,6.8),sharex=True)
    for i,model in enumerate(("vit","rn50")):
        for t in range(3):
            chart=ax[i,t]
            chart.axhline(0,color="#8a9298",linewidth=.8)
            for j,track in enumerate(("own","fixed_clean")):
                ref=lookup[model,track,t,0]["primary"]["inclusive"]["rate"]
                cases=[lookup[model,track,t,q] for q in (90,50,20)]
                for k,r in enumerate(cases):
                    rate=r["primary"]["inclusive"]["rate"]
                    ci=r["primary_pair"]["difference_new_minus_comparator"]["ci95"]
                    if rate is None or ref is None or ci is None:
                        continue
                    delta=(rate-ref)*100
                    chart.errorbar(k+(j-.5)*.14,delta,yerr=[[max(0,delta-ci[0]*100)],[max(0,ci[1]*100-delta)]],
                                   fmt="o" if j==0 else "s",color=COLORS[j],capsize=3,
                                   label=("Own top-4" if j==0 else "Fixed clean top-4") if k==0 else None)
            chart.set_xticks(range(3),["90","50","20"])
            chart.set_title(f"{MODELS[model]}  τ={lookup[model,'own',t,0]['tau']}",loc="left",fontweight="bold")
            chart.grid(axis="y",color="#e7ebed")
            if t==0: chart.set_ylabel("Δ hidden exposure (pp)")
            if i==1: chart.set_xlabel("JPEG quality")
    h,l=ax[0,0].get_legend_handles_labels()
    fig.legend(h,l,loc="upper center",bbox_to_anchor=(.5,.94),frameon=False,ncol=2)
    fig.suptitle("Paired JPEG pilot against clean scores",fontweight="bold",fontsize=16)
    fig.text(.10,.02,"300 fixed images per cell. K/D uses its condition-specific D. Whiskers: paired image bootstrap (2,000 draws), exploratory.",fontsize=9)
    fig.subplots_adjust(top=.83,bottom=.13,hspace=.40,wspace=.34)
    save(fig,out,"jpeg-paired-pilot")


def csv_summary(path, rows, keys, view=lambda r:r):
    columns=(*keys,"N","D","K","D_over_N","K_over_N","K_over_D","K_over_D_ci_low","K_over_D_ci_high",
             "finite_D","finite_K","joint_infeasible")
    with path.open("w",encoding="utf8",newline="") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(columns)
        for r in rows:
            s=view(r)
            writer.writerow([r[k] for k in keys] + [s["N"],s["D"],s["K"],s["D_over_N"]["rate"],
                s["K_over_N"]["rate"],s["inclusive"]["rate"],*(s["inclusive"]["wilson95"] or [None,None]),
                s["finite_only"]["den"],s["finite_only"]["num"],s["all_joint_infeasible"]])


def run(scratch,evidence,figures):
    evidence.mkdir(parents=True,exist_ok=True)
    figures.mkdir(parents=True,exist_ok=True)
    sources={"calibration-full":("summary.json","inputs.json","checks.json"),
             "calibration-smoke":("summary.json","checks.json"),
             "boundary-full":("summary.json","inputs.json","audit.json","greedy-counterexamples.jsonl.gz"),
             "boundary-smoke":("summary.json","audit.json"),"jpeg-full":("vit-receipt.json","rn50-receipt.json","image-receipts.json"),
             "jpeg-smoke":("vit-receipt.json","rn50-receipt.json","image-receipts.json"),
             "jpeg-eval-full":("summary.json","checks.json"),"jpeg-eval-smoke":("summary.json","checks.json"),
             "domain":("domains.json","sample-lock.json","audio-sample.json","inference.json","sonyc.json")}
    assets={}
    for folder,names in sources.items():
        sub=scratch/folder
        for name in names:
            if (sub/name).exists():
                shutil.copyfile(sub/name,evidence/f"{folder}-{name}")
        assets[folder]={p.name:dict(sha256=digest(p),bytes=p.stat().st_size) for p in sorted(sub.glob("*")) if p.is_file()}
    for mode in ("smoke","full"):
        for q in (90,50,20):
            files=sorted((scratch/f"jpeg-{mode}"/str(q)).glob("*.jpg"))
            if files:
                assets[f"jpeg-{mode}/{q}"]=dict(files=len(files),bytes=sum(p.stat().st_size for p in files),
                    per_image_receipt=f"jpeg-{mode}-image-receipts.json")
    calibration=json.loads((evidence/"calibration-full-summary.json").read_bytes())
    jpeg=json.loads((evidence/"jpeg-eval-full-summary.json").read_bytes())
    csv_summary(evidence/"calibration-cells.csv",calibration["cells"],("model","mapping","track","t","tau"))
    csv_summary(evidence/"jpeg-cells.csv",jpeg["cells"],("model","quality","track","tau"),lambda x:x["primary"])
    calibration_plot(calibration["cells"],figures)
    jpeg_plot(jpeg["cells"],figures)
    dump(evidence/"artifact-index.json",dict(root=str(scratch),assets=assets,protocol_sha256=digest(RUN/"protocol.json"),
         code={f.name:digest(f) for f in sorted(RUN.iterdir()) if f.suffix in {".py",".ps1"}}))
    print(f"Published {len(calibration['cells'])} calibration rows, {len(jpeg['cells'])} JPEG rows and checkpoint receipts",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for x in ("scratch","evidence","figures"):
        p.add_argument(f"--{x}",type=Path,required=True)
    a=p.parse_args()
    plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"axes.axisbelow":True,"pdf.fonttype":42})
    run(a.scratch,a.evidence,a.figures)
