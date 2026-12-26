"""Design audit using previously published counts only; no official test labels or pixels."""
import argparse
from math import sqrt
from pathlib import Path

from guard import P5, dump, read


def scenario(n, planned_d_fraction, event_rate, design_effect):
    eligible = round(n * planned_d_fraction)
    effective = eligible / design_effect
    z = 1.959963984540054
    half = z*sqrt(event_rate*(1-event_rate)/effective + z*z/(4*effective*effective))/(1+z*z/effective)
    return dict(n=n, planned_D=eligible, D_fraction=planned_d_fraction, event_rate=event_rate,
                assumed_design_effect=design_effect, effective_D=effective, illustrative_half_width=half)


def main(out):
    design = read(P5 / "evidence/holdout-full-summary.json")["test"]
    # Only publicly reported allocation/replacement aggregates enter the design review.
    alloc, actual = design["quota"], design["actual"]
    if len(alloc) != 90 or alloc != actual or sum(alloc.values()) != 3000:
        raise ValueError("Prior reported stratified allocation does not reconcile")
    n_frame = design["eligible"]
    dump(out / "design-review.json", {
        "frame_n": n_frame, "sample_n": sum(alloc.values()), "strata": len(alloc),
        "published_quota_by_stratum": alloc,
        "sampled_singleton_strata": sorted(k for k,v in alloc.items() if v == 1),
        "number_sampled_singleton_strata": sum(v == 1 for v in alloc.values()),
        "rejected_or_replaced_by_reason": design["failures"],
        "metadata_only_count": design["metadata_only_count"],
        "frame_stratum_populations_available_from_permitted_input": False,
        "individual_inclusion_probabilities": None, "design_weighted_rate": None,
        "design_based_interval": None,
        "finite_population_correction_if_hypothetical_global_srs":
            sqrt((n_frame - sum(alloc.values())) / (n_frame-1)),
        "actual_fpc": None,
        "fixed_cohort_estimand": "sum K / sum D on frozen accessible deduplicated IDs, conditional on the signed model and budgets",
        "frame_estimand": "ratio of frame totals K/D; first specify whether accessible unique-only frame is intended",
        "weighting_requirements": [
            "Need eligible N_h before and after each acceptance rule, and computable inclusion pi_i under the actual process.",
            "For an SRSWOR within each known stratum use w_i=N_h/n_h, weighted ratio of totals and linearization/replicate variance with FPC by stratum.",
            "Ranked same-stratum replacements depend on access and cross-stratum near-duplicate filtering. Replacements do not identify the missing outcomes or original-frame pi_i.",
            "Sampled singleton variances require prospective justified combining, a certainty stratum check or alternate sampling design. n_h=1 alone does not establish certainty.",
            "Use the current fixed-cohort fractions as descriptive quantities. Any displayed Wilson width is a hypothetical binomial/reference calculation, not a survey interval or a CI on deterministic cohort counts.",
        ],
        "scenarios_not_empirical": [scenario(3000, d, p, effect) for d in (.25,.5,.75,.9,1.)
                                    for p in (.01,.03,.05,.10) for effect in (1.,1.5,2.)],
        "official_test_metadata_access": "Historical aggregate quotas and rejection counts; no per-record stratum/labels used",
    })
    print(f"90 strata, 3000 allocations, {sum(v == 1 for v in alloc.values())} singleton strata", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
