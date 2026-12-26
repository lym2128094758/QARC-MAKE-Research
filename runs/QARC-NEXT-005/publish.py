"""Build compact reproducible evidence, physical-unit audit, and plots."""
import argparse
import csv
from itertools import combinations
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np

from shared import LOCK,RUN,digest,dump,paired,paired_draws,read_csv,read_rows


def jo(path):
    return json.loads(path.read_bytes())


def saved_l1(summary):
    records=[]
    for row in summary["checks"]:
        if "lp" not in row:
            continue
        check=row["lp"]
        decisions=[]
        for direction,ts in (("source",check["source_thresholds"]),("synchronized",check["synchronized_thresholds"])):
            result=check[direction]
            decisions.append(["infeasible" if result["status"]==2 else "uncertain" if result["status"]!=0 else
                              "at_boundary" if abs(result["objective"]-t)<=1e-8 else
                              "over" if result["objective"]>t else "within" for t in ts])
        if decisions[0]!=decisions[1]:
            raise ArithmeticError("physical LP decision mismatch")
        records.append(dict(model=row["model"],t=row["t"],id=row["id"],decisions_source=decisions[0],
                            decisions_sync=decisions[1],**check))
    if len(records)!=27:
        raise ArithmeticError("incorrect physical L1 check count")
    return records


def verify_replay(summary,rows):
    q=set(summary["q_mid"])
    complete={frozenset(x) for k in range(9) for x in combinations(q,k)}
    records={frozenset(r["released"]):r for r in rows}
    if len(rows)!=256 or set(records)!=complete:
        raise ValueError("release subset manifest incomplete")
    possible=[x for x,r in records.items() if r["feasible"]]
    opt=min(map(len,possible))
    if opt!=3 or sum(len(x)==3 for x in possible)!=1 or len(summary["greedy_released"])!=4:
        raise ValueError("greedy counterexample was not recovered")
    for released,r in records.items():
        if not r["feasible"]:
            barrier=r["blocking_path"]
            if barrier["residual"]<=0 or len(barrier["path"])<2:
                raise ArithmeticError("infeasible subset missing positive path residual")
        elif len(r["query_solution"])!=8:
            raise ValueError("missing feasible witness")
    if set(summary["minimum_valid_sets"][0]) not in possible:
        raise ValueError("unique size-three solution differs")


def output_plot(fig,folder,name):
    for suffix in ("png","pdf"):
        fig.savefig(folder/f"{name}.{suffix}",dpi=160,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def case_plot(info,folder):
    font=Path("C:/Windows/Fonts/msyh.ttc")
    cn=FontProperties(fname=font) if font.exists() else FontProperties(family="sans-serif")
    fig,(a,b)=plt.subplots(1,2,figsize=(11.2,4.9),gridspec_kw={"width_ratios":[1.4,1]})
    a.axis("off")
    a.text(0,1,"贪心释放顺序",fontproperties=cn,weight="bold",fontsize=13,transform=a.transAxes)
    for j,r in enumerate(info["greedy_trace"]):
        y=.85-j*.209
        path=" → ".join(r["path"]["path"])
        shade="#b45b27" if j==1 else "#176785"
        a.text(.01,y,f"{j+1}  {r['chosen']}    违规余量 {r['effective_gap']:.4f}",
               color=shade,fontproperties=cn,fontsize=12,transform=a.transAxes,weight="bold")
        a.text(.09,y-.074,path,fontproperties=cn,fontsize=10,transform=a.transAxes,color="#344955")
    counts=info["subset_histogram"]
    ks=np.arange(9)
    b.bar(ks,[counts[str(k)]["total"] for k in ks],color="#d8e0e3",label="释放子集")
    b.bar(ks,[counts[str(k)]["feasible"] for k in ks],color="#256f82",label="可行子集")
    b.set_xticks(range(9))
    b.set_xlabel("释放标签数",fontproperties=cn)
    b.set_ylabel("子集数",fontproperties=cn)
    b.legend(prop=cn,frameon=False)
    b.set_title("全部 256 个子集的独立枚举",fontproperties=cn,loc="left",fontsize=12)
    b.text(2.75,25,"最少释放 3 个\n恰有一个最优子集",fontproperties=cn,fontsize=10,color="#176785")
    fig.suptitle("真实同图同束反例  |  58fcde91e7cb4315 · ViT-B/32 · τ=.15",fontproperties=cn,fontsize=16)
    fig.text(.11,.023,"第 2 步释放的 /m/02w3_ws 不属于精确最优动作集。阈值束与 top-8 共用这一反例。",fontproperties=cn,fontsize=10)
    fig.subplots_adjust(top=.81,bottom=.16,wspace=.24)
    output_plot(fig,folder,"greedy-counterexample-zh")


def scale_plot(cells,folder):
    names={"vit":"ViT-B/32","rn50":"RN50","siglip":"SigLIP"}
    lookup={(r["model"],r["lane"],r["t"]):r for r in cells}
    fig,axes=plt.subplots(2,3,figsize=(12,6.5))
    for j,(model,label) in enumerate(names.items()):
        for i,key in enumerate(("D_over_N","inclusive")):
            ax=axes[i,j]
            for lane,shade,style in (("sync","#176785","o-"),("fixed","#b45b27","s--")):
                rows=[lookup[(model,lane,t)] for t in range(3)]
                ys=[100*r[key]["rate"] if r[key]["rate"] is not None else np.nan for r in rows]
                leg="Synchronized (overlays original)" if lane=="sync" else "Fixed absolute budgets"
                ax.plot([.15,.20,.30],ys,style,color=shade,label=leg,linewidth=2)
            ax.set_xticks([.15,.20,.30],[".15",".20",".30"])
            ax.grid(axis="y",color="#e7ebed")
            if j==0: ax.set_ylabel(("Eligibility D/N" if i==0 else "Conditional exposure K/D")+" (%)")
            if i==0: ax.set_ylim(-2,103); ax.set_title(label,loc="left",fontweight="bold")
            if i==1: ax.set_xlabel("Original background budget τ"); ax.set_ylim(bottom=-.3)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="upper center",bbox_to_anchor=(.5,.92),ncol=2,frameon=False)
    fig.suptitle("Affine transforms, fixed queries, and absolute budget units",fontsize=15,fontweight="bold")
    fig.text(.12,.02,"Three models × 3,000 images. y = 0.5x + 0.25. Each panel labels its own y scale.",fontsize=9)
    fig.subplots_adjust(top=.81,bottom=.12,wspace=.31,hspace=.40)
    output_plot(fig,folder,"affine-fixed-synchronized")


def audio_plot(summary,folder):
    cells=summary["cells"]
    fig,axes=plt.subplots(1,3,figsize=(11,3.8))
    for k,ax in zip((1,4,8),axes):
        for name,color in (("native","#176785"),("standardized","#b45b27")):
            rows=sorted((r for r in cells if r["mapping"]==name and r["k"]==k and r["track"]=="fixed_native"),key=lambda r:r["t"])
            ax.plot([.15,.20,.30],[100*r["inclusive"]["rate"] if r["inclusive"]["rate"] is not None else np.nan for r in rows],
                    "o-",color=color,label=name)
            for x,r in zip((.15,.20,.30),rows):
                if r["D"]:
                    ax.annotate(f"{r['K']}/{r['D']}",(x,100*r["inclusive"]["rate"]),
                                xytext=(3,7 if name=="native" else -12),textcoords="offset points",fontsize=8,color=color)
        ax.set_title(f"k={k}",loc="left",fontweight="bold")
        ax.set_xticks([.15,.20,.30])
        ax.set_xlabel("Background budget τ")
        ax.grid(axis="y",color="#e7ebed")
        ax.set_ylim(bottom=-.25)
    axes[0].set_ylabel("Conditional exposure K/D (%)")
    h,l=axes[0].get_legend_handles_labels()
    fig.legend(h,l,loc="upper center",bbox_to_anchor=(.5,.88),ncol=2,frameon=False)
    fig.suptitle("FSD50K development pilot | AST, fixed native queries",fontsize=14)
    fig.text(.09,.03,f"{summary['analysis']} CC0 development clips, {summary['fit']} disjoint fitting clips. Labels show K/D. D=0 is not estimable.",fontsize=9)
    fig.subplots_adjust(top=.71,bottom=.24,wspace=.34)
    output_plot(fig,folder,"audio-development-pilot")


def cell_csv(path,cells,keys):
    with path.open("w",encoding="utf8",newline="") as out:
        writer=csv.writer(out,lineterminator="\n")
        writer.writerow((*keys,"N","D","K","D_over_N","K_over_N","K_over_D","CI_lower","CI_upper","finite_K","finite_D","joint_infeasible"))
        for r in cells:
            ci=r["inclusive"]["wilson95"] or (None,None)
            writer.writerow([r[key] for key in keys]+[r["N"],r["D"],r["K"],r["D_over_N"]["rate"],r["K_over_N"]["rate"],
                r["inclusive"]["rate"],*ci,r["finite_only"]["num"],r["finite_only"]["den"],r["all_joint_infeasible"]])


def run(scratch,evidence,figures,audio):
    evidence.mkdir(parents=True,exist_ok=True)
    figures.mkdir(parents=True,exist_ok=True)
    files={
       "scale-full":("summary.json","inputs.json"),"scale-smoke":("summary.json",),
       "replay":("replay.json","replay-subsets.jsonl.gz","nonlinear.json","same_absolute_tau-rows.jsonl.gz","equal_count_tau-rows.jsonl.gz"),
       "holdout-full":("summary.json","metadata.json","test-manifest.csv","validation-manifest.csv","test-failures.json","validation-failures.json","independent-audit.json"),
       "holdout-smoke":("summary.json",),
       audio:("frontend.json","archive.json","ontology.json","summary.json","range-retries.json","fit-media.json","analysis-media.json"),
       "audio":("fit-media.json","frontend.json"),
    }
    if audio=="audio":
        files["audio"]=("frontend.json","archive.json","ontology.json","summary.json","range-retries.json","fit-media.json","analysis-media.json")
    asset_index={}
    for folder,items in files.items():
        f=scratch/folder
        for name in items:
            if (f/name).exists():
                shutil.copyfile(f/name,evidence/f"{folder}-{name}")
        asset_index[folder]={p.name:dict(bytes=p.stat().st_size,sha256=digest(p)) for p in sorted(f.glob("*")) if p.is_file()}
    scale=jo(scratch/"scale-full/summary.json")
    replay=jo(scratch/"replay/replay.json")
    verify_replay(replay,list(read_rows(scratch/"replay/replay-subsets.jsonl.gz")))
    dump(evidence/"physical-l1-decisions.json",saved_l1(scale))
    cell_csv(evidence/"affine-cells.csv",scale["cells"],("model","t","tau","lane"))
    scale_plot(scale["cells"],figures)
    case_plot(replay,figures)
    if (scratch/audio/"summary.json").exists():
        s=jo(scratch/audio/"summary.json")
        if s.get("cells"):
            cell_csv(evidence/"audio-cells.csv",s["cells"],("mapping","k","t","track"))
            audio_plot(s,figures)
            rows=list(read_rows(scratch/audio/"analysis-outcomes.jsonl.gz"))
            draws=paired_draws([r["i"] for r in rows])
            paired_cells=[]
            for k in (1,4,8):
                for t in range(3):
                    for track in ("fixed_native","own"):
                        a=[r for r in rows if r["mapping"]=="standardized" and r["k"]==k and r["t"]==t and track in r["tracks"]]
                        b=[r for r in rows if r["mapping"]=="native" and r["k"]==k and r["t"]==t and track in r["tracks"]]
                        if {r["id"] for r in a}!={r["id"] for r in b}:
                            raise ArithmeticError("unpaired development media")
                        paired_cells.append(dict(k=k,t=t,track=track,**paired(a,draws,b)))
            dump(evidence/"audio-paired.json",dict(scope="per developmental recording; descriptive with small conditional support",
                       draws=2000,seed=20261227,cells=paired_cells))
    manifests={p.stem:len(read_csv(p)) for p in evidence.glob("holdout-full-*-manifest.csv")}
    dump(evidence/"artifact-index.json",dict(root=str(scratch),protocol_sha256=digest(RUN/"protocol.json"),
         assets=asset_index,holdout_manifests=manifests,
         code={p.name:digest(p) for p in sorted(RUN.glob("*.py"))},audio_result_folder=audio))
    print("Evidence exported; the stored 256-subset replay and physical L1 decisions were independently checked")


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    for key in ("scratch","evidence","figures"):
        p.add_argument(f"--{key}",type=Path,required=True)
    p.add_argument("--audio",default="audio-retry")
    a=p.parse_args()
    plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
    run(a.scratch,a.evidence,a.figures,a.audio)
