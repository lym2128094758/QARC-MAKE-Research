"""Tables, editable vector figures and verifiable published records for NEXT-008."""
import argparse
from collections import Counter
import csv
from pathlib import Path
import shutil

import numpy as np

from protocol import P4,RUN,check,digest,dump,read,rows

METHODS={"exact":"Exact","lowest":"Lowest confidence","violation":"Highest violation","random":"Random (50 per image)"}
DS={"old":"Open Images (old exploratory)","coco":"COCO-Stuff"}
METRICS={"K_D":"K/D","K_N":"K/N","D_N":"D/N"}


def csv_table(path, records):
    with path.open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(records)


def published_pilot(lock):
    prior=check(P4/"evidence/jpeg-eval-full-summary.json",lock["inputs_sha256"]["old_jpeg_published_stats"])
    z=read(prior)
    return dict(
        scope="historical Open Images 300-image JPEG pilot, old clean five-fold calibration applied out of fold; ViT",
        source_sha256=digest(prior),
        subset="primary old pilot, excludes supplemental six thumbnails; no analytical rerun",
        cells=[dict(quality=r["quality"],track=r["track"],tau=r["tau"],
                    **{k:r["primary"][k] for k in ("N","D","K","D_over_N","K_over_N","inclusive","finite_only","all_joint_infeasible")},
                    pair=r["primary_pair"],overlap=r["mean_own_overlap"])
               for r in z["cells"] if r["model"]=="vit" and r["t"]==1])


def plots(figures,withdraw,jpeg,repair):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size":10,"svg.fonttype":"none","pdf.fonttype":42,
                         "axes.spines.top":False,"axes.spines.right":False})
    colors=("#2a6589","#a96337","#529187","#717781")
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.5),sharey=True,layout="constrained")
    for (key,doc),ax in zip(withdraw.items(),axes,strict=True):
        locations=np.arange(4)
        for offset,d,shade in ((-.14,"1",colors[0]),(.14,"0",colors[1])):
            spec=doc["budget"][d]["policy"]
            means=[spec[method]["withdrawals"]["mean"] for method in METHODS]
            ax.barh(locations+offset,means,height=.24,color=shade,label=f"Retained edit budget {d}")
            for y,v in zip(locations+offset,means,strict=True):
                ax.annotate(f"{v:.2f}",(v,y),xytext=(4,0),textcoords="offset points",va="center",fontsize=8)
        ax.set_title(f"{DS[key]} · {doc['n']} hidden events")
        ax.set(xlim=(0,4.25),xlabel="Mean withdrawn labels per image")
        ax.grid(axis="x",alpha=.2)
    axes[0].set_yticks(np.arange(4),list(METHODS.values()))
    axes[0].invert_yaxis()
    axes[1].legend(loc="upper right",frameon=False,fontsize=8)
    fig.suptitle("M5 · The same events under two withdrawal definitions",fontsize=13)
    save(fig,figures,"m5-withdrawal")
    plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(10.5,4.6),layout="constrained")
    for j,track in enumerate(("fixed_clean","own")):
        selected=[c for c in jpeg["cells"] if c["track"]==track and c["quality"]]
        for y,c in enumerate(selected):
            mark=y+(.1 if j else -.1)
            p=c["paired_vs_clean"]
            val=p["common_rate_diff"]
            if val is None:
                axes[0].annotate("No common D",(0,mark))
            else:
                a,b=p["difference_common_D"]["ci95"]
                axes[0].hlines(mark,100*a,100*b,color=colors[j],linewidth=2)
                axes[0].scatter(100*val,mark,s=24,color=colors[j],
                                label=("Fixed clean query" if j==0 else "Own query") if y==0 else None,zorder=4)
            axes[1].barh(mark,p["common_transitions"]["01"],height=.16,color=colors[j])
            axes[1].barh(mark,-p["common_transitions"]["10"],height=.16,color=colors[j],alpha=.62)
            axes[1].text(p["common_transitions"]["01"]+1,mark,str(p["common_transitions"]["01"]),va="center",fontsize=8)
            axes[1].text(-p["common_transitions"]["10"]-1,mark,str(p["common_transitions"]["10"]),ha="right",va="center",fontsize=8)
    for ax in axes:
        ax.axvline(0,color="#4f5558",linewidth=.7,linestyle="--")
        ax.set_yticks([0,1,2],["Q90","Q50","Q20"])
        ax.set_ylim(2.55,-.53)
        ax.grid(axis="x",alpha=.2)
    axes[0].set_title("A  ·  Common D paired change")
    axes[0].set_xlabel("K/D difference (percentage points)")
    axes[0].legend(frameon=False,fontsize=8,loc="best")
    axes[1].set_title("B  ·  Hidden events in common D")
    axes[1].set_xlabel("Disappeared (left)  ·  Emerged (right)")
    axes[1].margins(x=.22)
    fig.suptitle("M6 · COCO-Stuff real JPEG re-encoding vs clean\n3,998 images, ViT-B/32, 95% paired image bootstrap intervals",fontsize=12)
    save(fig,figures,"m6-jpeg")
    plt.close(fig)

    fig,ax=plt.subplots(figsize=(8.5,3.8),layout="constrained")
    for i,(ds,methods) in enumerate(repair.items()):
        for j,method in enumerate(("greedy","confidence_order")):
            r=methods[method]
            z=r["paired_gap"]
            y=i*2+j
            a,b=z["ci95"]
            ax.hlines(y,a,b,color=colors[j],linewidth=2)
            ax.scatter(r["mean_gap"],y,s=28,color=colors[j])
            ax.annotate(f'{r["suboptimal"]:,}/{r["finite"]:,} suboptimal',(b,y),
                        xytext=(6,0),textcoords="offset points",va="center",fontsize=8)
    ax.set_yticks(range(4),[f"{DS[d]} · {method}" for d in repair for method in ("greedy","confidence order")])
    ax.set(xlim=(-.015,.49),xlabel="Mean additional L0 edits relative to exact matching",
           )
    fig.suptitle("Real-data repair baselines · joint-feasible bundles",fontsize=12)
    ax.invert_yaxis()
    ax.grid(axis="x",alpha=.2)
    save(fig,figures,"repair-baselines")
    plt.close(fig)


def save(fig,where,name):
    for fmt in ("svg","pdf","png"):
        path=where/f"{name}.{fmt}"
        fig.savefig(path,dpi=180)
        if fmt=="svg":
            raw=path.read_bytes()
            path.write_bytes(b"\n".join(line.rstrip() for line in raw.split(b"\n")))


def run(out):
    scope=read(RUN/"protocol.json")
    evidence=RUN/"evidence"
    fig=RUN/"figures"
    spec={}
    stats=[]
    repairs=[]
    coverage=[]
    directories={}
    for ds in DS:
        main=read(out/f"{ds}-m5-summary.json")
        spec[ds]=main
        directories[f"{ds}-m5-summary.json"]=out/f"{ds}-m5-summary.json"
        directories[f"{ds}-repair-baselines.jsonl.gz"]=out/f"{ds}-repair-baselines.jsonl.gz"
        for budget,details in main["budget"].items():
            name=f"{ds}-m5-delta{budget}.jsonl.gz"
            directories[name]=out/name
            for key,s in details["policy"].items():
                for category,n in sorted(details["coverage"][key].items()):
                    action,label=category.split("_",1)
                    coverage.append(dict(dataset=ds,budget=budget,policy=key,action=action,label_status=label,count=n))
                interval=details["difference_vs_exact"].get(key)
                stats.append(dict(dataset=ds,retained_edit_budget=budget,strategy=key,images=main["n"],
                    n_feasible=s["feasible"],n_attempted=s["attempted"],mean_withdrawn=s["withdrawals"]["mean"],
                    mean_retained=s["retained"]["mean"],mean_retained_edited=s["retained_edits"]["mean"],
                    mean_displayed_l1=s["displayed_l1"]["mean"],lower_bound_misses=s["lower_bound_misses"],
                    paired_mean_difference_vs_exact=None if interval is None else interval["mean_delta"],
                    ci_low=None if interval is None else interval["ci95"][0],
                    ci_high=None if interval is None else interval["ci95"][1]))
        for method in ("greedy","confidence_order"):
            r=main["joint_repair"][method]
            repairs.append(dict(dataset=ds,method=method,reused=r["reused"],joint_feasible=r["finite"],
                                joint_infeasible=r["infeasible"],suboptimal=r["suboptimal"],max_gap=r["max_gap"],
                                mean_gap=r["mean_gap"],ci_low=r["paired_gap"]["ci95"][0],
                                ci_high=r["paired_gap"]["ci95"][1]))
    stage=out/"m6"
    jpeg=read(stage/"summary.json")
    if read(stage/"audits.json")["discrepancies"]:
        raise ValueError("JPEG independent discrepancies block publication")
    for name,d in jpeg["row_hashes"].items():
        directories[f"m6-{name}"]=check(stage/name,d)
    directories["m6-summary.json"]=stage/"summary.json"
    directories["m6-audits.json"]=stage/"audits.json"
    directories["formal-handoff.json"]=out/"formal-handoff.json"
    scoring=out/"m6-score"
    directories["m6-inference.json"]=scoring/"summary.json"
    directories["m6-clean-smoke.json"]=scoring/"clean-smoke.json"
    for quality in scope["m6"]["qualities"]:
        item=read(scoring/f"q{quality}/receipt.json")
        directories[f"m6-q{quality}-receipt.json"]=scoring/f"q{quality}/receipt.json"
        directories[f"m6-q{quality}-media.jsonl.gz"]=check(scoring/f"q{quality}/media.jsonl.gz",item["media_sha256"])
    for name,source in directories.items():
        shutil.copyfile(source,evidence/name)

    # Include algorithm-gap and newly/previously hidden examples, while the
    # full per-image rows retain every eligible and ineligible state.
    failure_cases=[]
    for d in DS:
        for item in rows(evidence/f"{d}-repair-baselines.jsonl.gz"):
            if item["l0"] is None:
                continue
            gap={name:len(item[name]["edits"])-item["l0"] for name in ("confidence_order","greedy")}
            if max(gap.values())>0:
                failure_cases.append(dict(dataset=d,id=item["id"],gap=gap,query=item["q"],exact=item["l0"]))
    dump(evidence/"real-baseline-gaps.json",failure_cases)
    dump(evidence/"archived-old-jpeg-pilot.json",published_pilot(scope))
    m6stats=[]
    for c in jpeg["cells"]:
        p=c["paired_vs_clean"]
        t=p["common_transitions"]
        q=p["difference_common_D"]["ci95"]
        m6stats.append(dict(quality=c["quality"],track=c["track"],N=c["N"],D=c["D"],K=c["K"],
                            D_over_N=c["D_N"]["rate"],K_over_N=c["K_N"]["rate"],K_over_D=c["K_D"]["rate"],
                            joint_infeasible=c["joint_infeasible"],common_D=p["common_D"],new_D_enter=p["new_D_enter"],
                            old_D_exit=p["old_D_exit"],gone=t["10"],emerged=t["01"],persistent=t["11"],
                            common_D_delta=p["common_rate_diff"],ci_low=q[0] if q else None,ci_high=q[1] if q else None,
                            same_query_set=c["exact_query_set_matches"],mean_overlap=c["mean_overlap"]))
    csv_table(evidence/"m5-table.csv",stats)
    csv_table(evidence/"m5-label-coverage.csv",coverage)
    csv_table(evidence/"m6-table.csv",m6stats)
    csv_table(evidence/"repair-baseline-table.csv",repairs)
    plots(fig,spec,jpeg,{d:s["joint_repair"] for d,s in spec.items()})
    dump(evidence/"artifact-index.json",dict(protocol_sha256=digest(RUN/"protocol.json"),
        artifacts={f.relative_to(RUN).as_posix():dict(bytes=f.stat().st_size,sha256=digest(f))
                   for name in ("evidence","logs","figures") for f in sorted((RUN/name).iterdir())
                   if f.is_file() and f.name not in {"artifact-index.json","publication.log","verification.log"}}))
    print("Released M5/M6 and baseline tables, input hashes, positive/negative rows and editable SVGs.",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args().out)
