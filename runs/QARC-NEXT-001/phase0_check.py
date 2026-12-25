"""Recompute historical count-based quantities and bound the unresolved L0 impact."""
import argparse
import json
import math
from pathlib import Path
import re
from statistics import NormalDist
import subprocess


ROOT = Path(__file__).resolve().parents[2]


def wilson(k, n):
    z = NormalDist().inv_cdf(0.975)
    center = (k + z*z/2) / (n + z*z)
    radius = z * math.sqrt(k*(n-k)/n + z*z/4) / (n + z*z)
    return [k/n, max(0., center-radius), min(1., center+radius)]


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--upstream", type=Path, required=True)
    cli.add_argument("--ref", required=True)
    cli.add_argument("--out", type=Path, required=True)
    opts = cli.parse_args()
    phase = ROOT / "phase0"
    previous = json.loads((phase / "historical_tables.json").read_bytes())
    tables = (phase / "Experiments-Tables.md").read_text(encoding="utf-8-sig")
    handoff = subprocess.check_output(["git", "-C", str(opts.upstream), "show",
        opts.ref + ":paper-MAKE-E-L0/NEXT_AUTHOR_HANDOFF_20261223.md"]).decode("utf-8-sig")
    assert "29/3,000" in handoff and "126/188" in handoff
    stats = []
    for model, t, original, declared, anti, _ in previous["L0"]:
        k, d = map(int, original.replace(",", "").split("/"))
        a = int(anti.split("/")[0])
        assert round(k/d*100, 2) == float(declared.split("%")[0])
        extras = 3000 - d
        stats.append(dict(model=model, background_tau=t, history_k=k, history_d=d,
                          rate_and_wilson_95=wilson(k, d), antichain_events=a,
                          antichain_fraction_wilson_95=wilson(a, k),
                          exact_model_bound=dict(denominator=[d, 3000], max_old_only_on_common=k,
                                max_new_only_outside_old=extras, possible_new_rate=[0, (k+extras)/3000])))
    vit = stats[:3]
    top4_den = [x["history_d"] for x in vit] + [3000]
    n_anti4 = int(re.search(r"\| Tested anti4 bundles \(all singles feasible\) \| ([\d,]+)",
                            tables).group(1).replace(",", ""))
    assert sum(top4_den) == n_anti4
    receipt = subprocess.check_output(["git", "-C", str(opts.upstream), "show",
        opts.ref + ":paper-MAKE-E-L0/audit/round2/Verification-Receipts.json"]).decode("utf-8-sig")
    assert "'tested': 10547" in receipt and "'tn': 10544" in receipt
    script = subprocess.check_output(["git", "-C", str(opts.upstream), "show",
        opts.ref + ":paper-MAKE-E-L0/repro/scripts/step0_confirm.py"]).decode("utf-8-sig")
    at = [i for i,l in enumerate(script.splitlines(), 1) if 'eq["tested"] +=' in l or
          'st["finite"] +=' in l or 'l0[tau]["den"] +=' in l]
    assert len(at) >= 3
    assert len(previous["M5"]) == 3 and len(previous["M6"]) == 12
    payload = dict(source_kind="frozen aggregate report only", upstream=opts.ref, top4=stats,
                   top4_vit_events=sum(x["history_k"] for x in vit),
                   top4_vit_antichain_events=sum(x["antichain_events"] for x in vit),
                   top4_vit_unique_bundle_antichain_wilson_95=wilson(126, 188),
                   top4_vit_event_antichain_wilson_95=wilson(162, 240),
                   a_layer_wilson_95=wilson(29, 3000),
                   anti4=dict(aggregate_only=n_anti4, per_budget=None,
                              top4_denominators_cited_for_total=top4_den,
                              distinct_accumulator_source_lines=at),
                   m5_cell_count=len(previous["M5"]), m6_condition_count=len(previous["M6"]),
                   m6_paired_test=None)
    with opts.out.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
    print("Historical aggregates recomputed, anti4 per-budget counts and M6 paired effects unavailable.")


if __name__ == "__main__":
    main()
