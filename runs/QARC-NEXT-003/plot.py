"""Render exploratory figures directly from the published JSON summaries."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


COLORS = ["#16697a", "#b45b27", "#7a4b9b", "#567556"]
MODELS = {"vit": "ViT-B/32", "rn50": "RN50", "siglip": "SigLIP"}
METHODS = {"greedy": "Greedy local", "confidence": "Confidence-order", "projection": "L1 projection",
           "exact": "Exact minimum", "lowest": "Lowest confidence", "violation": "Highest violation", "random": "Random (50 draws)"}


def finish(fig, out, name):
    fig.savefig(out / (name+".png"), dpi=170, bbox_inches="tight", facecolor="white")
    fig.savefig(out / (name+".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def forest(ax, groups, title):
    ticks = range(len(groups))
    for j, (label, row, shade) in enumerate(groups):
        result = row["revised"]["inclusive"]
        d, k = result["den"], result["num"]
        if d:
            v = 100*result["rate"]
            lo, hi = np.array(result["wilson95"])*100
            ax.errorbar(v, j, xerr=[[max(0,v-lo)], [max(0,hi-v)]], fmt="o", color=shade,
                        capsize=3, markersize=4.5)
        ax.text(1.015, j, f"{k:,}/{d:,}" if d else "N/E", transform=ax.get_yaxis_transform(),
                va="center", fontsize=8.5, color="#253841")
    ax.set_yticks(ticks, [label for label, _, _ in groups], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Hidden exposure among eligible bundles (%)")
    ax.set_title(title, loc="left", fontweight="bold")
    ax.text(1.015, 1.015, "K / D", transform=ax.transAxes, fontsize=8, color="#253841")
    ax.grid(axis="x", color="#e6e9eb")
    ax.set_xlim(left=0)


def diagnostic_figure(cells, out):
    key = {(r["model"], r["family"], r["k"], r["t"]): r for r in cells}
    groups = []
    for model, family in (("vit", "top"), ("rn50", "top"), ("siglip", "top"), ("siglip", "fixed_vit")):
        shade = COLORS[len(groups)//3]
        label = MODELS[model] + (" fixed ViT query" if family == "fixed_vit" else "")
        for t in range(3):
            if row := key.get((model, family, 4, t)):
                groups.append((f"{label}  τ={row['tau']}", row, shade))
    settings = [("top", 1, "Top-1"), ("top", 2, "Top-2"), ("top", 4, "Top-4"), ("top", 8, "Top-8"),
                ("threshold", 0, "Threshold"), ("random", 4, "Random"), ("antichain", 4, "Antichain"),
                ("shared_ancestor", 4, "Shared ancestor"), ("shared_descendant", 4, "Shared descendant")]
    control = [(label, key["vit", family, k, 1], COLORS[0] if family == "top" else COLORS[1])
               for family, k, label in settings]
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 6.1), gridspec_kw={"wspace": .68})
    forest(axs[0], groups, "A  Top-4 across models")
    forest(axs[1], control, "B  ViT-B/32 query families at τ=0.20")
    fig.suptitle("Figure 3  |  Hidden exposure on the public cohort", fontsize=16, fontweight="bold", y=.98)
    fig.text(.11, .018, "Single-dataset exploration. D: every singleton costs at most one edit. "
             "K: joint cost exceeds one, including infeasibility. Whiskers: Wilson 95%.", fontsize=9)
    fig.subplots_adjust(top=.86, bottom=.14)
    finish(fig, out, "figure-3-hidden-exposure")


def repair_figure(rows, out):
    names = ("greedy", "confidence", "projection")
    fig, axs = plt.subplots(1, 2, figsize=(10.2, 4.4), sharey=True)
    for ax, model in zip(axs, ("vit", "rn50")):
        current = [r for r in rows if r["model"] == model]
        centers = np.arange(len(current))
        for p, name in enumerate(names):
            values = [100*r["baseline"][name]["within_edit_budget"]/r["baseline"][name]["verified_feasible"] for r in current]
            ax.bar(centers + (p-1)*.23, values, .21, label=METHODS[name], color=COLORS[p])
        ax.set_xticks(centers, [f"τ={r['tau']}\nn={r['baseline']['greedy']['verified_feasible']:,}" for r in current])
        ax.set_title(MODELS[model], loc="left", fontweight="bold")
        ax.set_ylim(0, 108)
        ax.grid(axis="y", color="#e6e9eb")
    axs[0].set_ylabel("Verified repairs using at most one query edit (%)")
    handles, labels = axs[1].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=9, frameon=False, loc="lower center", bbox_to_anchor=(.5, .065), ncol=3)
    fig.suptitle("Repair baselines on feasible top-4 instances", fontsize=15, fontweight="bold")
    fig.text(.13, .015, "Each cell starts with 3,000 evaluations. Denominator: jointly feasible top-4 instances.", fontsize=9)
    fig.subplots_adjust(bottom=.28, top=.85)
    finish(fig, out, "baseline-repair")


def withdrawal_figure(rows, out):
    names = ("exact", "lowest", "violation", "random")
    fig, axs = plt.subplots(2, 2, figsize=(10.8, 7.2), sharex=True, sharey=True)
    for i, model in enumerate(("vit", "rn50")):
        subset = [r for r in rows if r["model"] == model]
        for delta in (0,1):
            ax = axs[i, delta]
            values = [r["withdrawal"][delta] for r in subset]
            for p, name in enumerate(names):
                methods = [r["methods"][name] for r in values]
                ax.plot([100*r["coverage_among_feasible"] if r["coverage_among_feasible"] is not None else np.nan for r in methods],
                        [r["mean_removed"] if r["mean_removed"] is not None else np.nan for r in methods],
                        color=COLORS[p], marker=("o", "s", "^", "D")[p], linewidth=1.25,
                        label=METHODS[name], alpha=.9)
            ax.set_title(f"{MODELS[model]}   δ={delta}   K={','.join(str(v['union_hidden_K']) for v in values)}",
                         loc="left", fontsize=10, fontweight="bold")
            ax.grid(color="#e6e9eb")
            ax.set_xlim(0, 65)
    axs[0,0].legend(fontsize=8, frameon=False)
    fig.supylabel("Mean withdrawn labels per feasible bundle")
    fig.supxlabel("Bundles retaining at least one known label (%)", y=.065)
    fig.suptitle("Figure 4  |  Withdrawals and annotation coverage", fontsize=16, fontweight="bold", y=.98)
    fig.text(.09, .02, "Each line links τ=.15, .20, .30. K: union of legacy and revised top-4 hidden events per budget. "
             "Random draws are clustered by image.", fontsize=8.6)
    fig.subplots_adjust(bottom=.13, top=.89, hspace=.33, wspace=.16)
    finish(fig, out, "figure-4-withdrawal")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--evidence", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.right": False, "axes.spines.top": False,
                         "axes.axisbelow": True, "pdf.fonttype": 42})
    diagnostic = json.loads((args.evidence / "diagnostic.json").read_bytes())
    repairs = json.loads((args.evidence / "baselines-m5.json").read_bytes())
    diagnostic_figure(diagnostic["cells"], args.out)
    repair_figure(repairs, args.out)
    withdrawal_figure(repairs, args.out)
