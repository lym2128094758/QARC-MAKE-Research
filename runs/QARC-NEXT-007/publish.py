"""Release tables, plots and evidence for the audited signed prevalence estimate."""
import argparse
import csv
from pathlib import Path
import shutil

from audit import P6, RUN, SIGNED, check, emit, read, sha

METRICS = {
    "K_D": ("Primary conditional prevalence","K/D"),
    "D_N": ("Singleton-eligible share","D/N"),
    "K_N": ("Hidden-event share of evaluated images","K/N"),
    "finite_only": ("Conditional prevalence, finite joint only","K/D finite-only"),
}


def format_ratio(record):
    if record["rate"] is None:
        return "--","--"
    p = f'{100*record["rate"]:.2f}'
    ci = "--".join(f"{100*x:.2f}" for x in record["wilson95"])
    return p,ci


def tables(out, main):
    ratios = main["ratio_summary"]
    protocol = main["formal_scope"]
    path = out/"table-main.csv"
    with path.open("w",encoding="utf8",newline="") as stream:
        writer=csv.writer(stream,lineterminator="\n")
        writer.writerow(["metric","definition","scope","numerator","denominator","rate",
                         "Wilson95_reference_low","Wilson95_reference_high","allocated_n","unresolved"])
        for k,(label,name) in METRICS.items():
            r=ratios[k]
            lo,hi = r["wilson95"] or (None,None)
            writer.writerow([name,label,protocol,r["numerator"],r["denominator"],r["rate"],
                             lo,hi,main["total_allocated"],main["unresolved"]])
    rows = [
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"Outcome & Count & Rate (\%) & Wilson 95\% reference (\%) \\",
        r"\midrule",
    ]
    for key,(label,_) in METRICS.items():
        r = ratios[key]
        point,ci = format_ratio(r)
        rows.append(f'{label} & {r["numerator"]:,}/{r["denominator"]:,} & {point} & {ci} '+r"\\")
    rows.extend([
        r"\bottomrule",
        r"\end{tabular}",
        f'% Allocated {main["total_allocated"]:,}; unresolved {main["unresolved"]:,}. Joint infeasible {ratios["joint_infeasible"]:,}; among D, {ratios["conditional_joint_infeasible"]:,}.',
        "% Descriptive for the frozen accessible deduplicated Open Images V4 test cohort.",
    ])
    (out/"table-main.tex").write_bytes(("\n".join(rows)+"\n").encode("utf8"))


def plot(figures, main):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    from matplotlib.patches import Patch

    n = main["total_allocated"]
    r = main["ratio_summary"]
    values = [r["K"],r["D"]-r["K"],r["N"]-r["D"],main["unresolved"]]
    colors = ("#ad5029","#2c6684","#d1dce2","#393939")
    labels = ("Hidden event","Eligible without hidden event","Outside singleton support","Unresolved")
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                         "pdf.fonttype":42,"svg.fonttype":"none"})
    fig,(left,right)=plt.subplots(1,2,figsize=(10.5,4.1),layout="constrained")
    start = 0
    for count,color,label in zip(values,colors,labels,strict=True):
        left.barh(0,count,left=start,height=.36,color=color)
        if count:
            left.text(start+count/2,0,f"{count:,}",ha="center",va="center",fontsize=8,
                      color="white" if label in labels[:2] else "#1b2b35",
                      rotation=90 if count<n/20 else 0)
        start += count
    left.set(xlim=(0,n),ylim=(-.72,.65),yticks=[],xlabel="Images",
             title=f"A    Cohort accounting  ·  N = {n:,}")
    legend = [Patch(facecolor=c,label=f"{s} ({k:,})") for k,c,s in zip(values,colors,labels,strict=True)]
    left.legend(handles=legend,loc="lower center",bbox_to_anchor=(.5,.01),ncol=2,
                frameon=False,fontsize=8)

    for y,key in enumerate(("K_D","K_N")):
        q = r[key]
        lo,hi = q["wilson95"]
        point=q["rate"]
        right.errorbar(point,y,xerr=[[point-lo],[hi-point]],fmt="o",color=colors[y],
                       capsize=4,lw=2,markersize=6)
        right.annotate(f'{q["numerator"]:,}/{q["denominator"]:,}',(hi,y),
                       xytext=(5,0),textcoords="offset points",va="center",fontsize=9)
    right.set(xlim=(0,.065),yticks=[0,1],yticklabels=["K/D · primary","K/N"],
              xlabel="Hidden events (%)",title="B    Prevalence and Wilson reference intervals",
              ylim=(1.7,-.7))
    right.xaxis.set_major_formatter(PercentFormatter(xmax=1,decimals=0,symbol=""))
    right.grid(axis="x",alpha=.25)
    fig.suptitle("Open Images V4 test | frozen ViT-B/32 own top-4",fontsize=14)
    for suffix in ("png","pdf"):
        fig.savefig(figures/f"open-images-test-primary.{suffix}",dpi=190)
    plt.close(fig)


def run(root):
    dest,figures=RUN/"evidence",RUN/"figures"
    main = read(root/"eval/prevalence.json")
    proof = read(root/"audit/summary.json")
    infer = read(root/"inference/score-receipt.json")
    check(RUN/"approved.json",SIGNED)
    if (proof["status"]!="PASS" or proof["discrepancies"] or proof["configuration_sha256"]!=SIGNED or
            main["configuration_sha256"]!=SIGNED or proof["score_sha256"]!=infer["scores_sha256"] or
            proof["raw_per_image_sha256"]!=main["per_image_sha256"]):
        raise ValueError("Independent release gate failed")
    check(RUN/"audit.py",proof["audit_implementation_sha256"])
    check(root/"eval/per-image.jsonl.gz",main["per_image_sha256"])
    check(root/"audit/per-image-audit.jsonl.gz",proof["per_image_audit_sha256"])
    source = {
        "prevalence.json":"eval/prevalence.json",
        "per-image.jsonl.gz":"eval/per-image.jsonl.gz",
        "independent-audit.json":"audit/summary.json",
        "per-image-audit.jsonl.gz":"audit/per-image-audit.jsonl.gz",
        "score-receipt.json":"inference/score-receipt.json",
        "inference-binding.json":"inference/binding.json",
        "first-batch.json":"inference/batch-0000.json",
    }
    for named,file in source.items():
        shutil.copyfile(root/file,dest/named)
    tables(dest,main)
    plot(figures,main)
    emit(dest/"artifact-index.json",dict(configuration_sha256=SIGNED,
         original_prevalence_sha256=sha(root/"eval/prevalence.json"),
         validation_fit_parameters_sha256=sha(P6/"evidence/vit-parameters.json"),
         full_score_matrix_local_only_sha256=infer["scores_sha256"],
         artifacts={path.relative_to(RUN).as_posix():dict(bytes=path.stat().st_size,sha256=sha(path))
                    for section in ("evidence","figures","logs") for path in sorted((RUN/section).iterdir())
                    if path.is_file() and path.name not in {"artifact-index.json","publication.log","verify-release.log"}}))
    print("Verified outcome and auditor SHA-256 links; exported four primary-table rows, PDF/PNG, and per-image evidence.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args().out)
