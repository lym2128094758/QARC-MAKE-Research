"""Paired ratio/transition summaries with reusable cluster multiplicities."""
from collections import Counter
from math import sqrt

import numpy as np
from scipy.stats import binomtest


def counts(rows):
    evaluated = [r for r in rows if r["status"] == "evaluated"]
    eligible = [r for r in evaluated if not any(value not in (0, 1) for value in r["single"])]
    joint_failures = sum(r["l0"] is None for r in eligible)
    finite_events = sum(r["l0"] is not None and r["l0"] > 1 for r in eligible)
    events = joint_failures + finite_events
    if any(r["k"] == 1 and (r["l0"] is None or r["l0"] > 1) for r in eligible):
        raise ArithmeticError("k=1 cannot conceal a joint event")
    if any(r["l0"] is not None and len(r["edits"]) != r["l0"] for r in evaluated):
        raise ArithmeticError("Saved edit list does not match L0")
    n, d = len(evaluated), len(eligible)

    def prop(a, b):
        if not b:
            return dict(numerator=a, denominator=b, rate=None, wilson95=None)
        z = 1.959963984540054
        m = (a + z*z/2) / (b + z*z)
        radius = z*sqrt(a*(b-a)/b + z*z/4) / (b+z*z)
        return dict(numerator=a, denominator=b, rate=a/b,
                    wilson95=[max(0., m-radius), min(1., m+radius)])

    return dict(N=n, D=d, K=events, D_N=prop(d,n), K_N=prop(events,n), K_D=prop(events,d),
                finite_only=prop(finite_events,d-joint_failures),
                joint_infeasible=sum(r["l0"] is None for r in evaluated),
                conditional_joint_infeasible=joint_failures,
                statuses=dict(Counter(r["status"] for r in rows)),
                unique_image_query_bundles=len({(r["id"], tuple(sorted(r["q"]))) for r in evaluated}),
                numerical_boundary_rows=sum(r.get("boundary", False) for r in rows))


def flags(rows):
    values = np.zeros((len(rows), 3), dtype=np.int8)
    for i, r in enumerate(rows):
        if r["status"] != "evaluated":
            continue
        d = all(v in (0, 1) for v in r["single"])
        values[i] = [1, d, d and (r["l0"] is None or r["l0"] > 1)]
    return values


def bootstrap(groups, draws=2000, seed=20261227):
    """Return cluster multiplicities. The same multiplicity is reused across paired arms."""
    levels = sorted(set(groups))
    if not levels:
        raise ValueError("At least one cluster is required")
    keys = {key: i for i, key in enumerate(levels)}
    ix = np.asarray([keys[g] for g in groups])
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(levels), size=(draws, len(levels)), dtype=np.int32)
    multiplicities = np.zeros(picks.shape, dtype=np.float32)
    np.add.at(multiplicities, (np.arange(draws)[:, None], picks), 1)
    return multiplicities, ix


def draw_totals(matrix, draws):
    weights, ix = draws
    if len(ix) != len(matrix):
        raise ValueError("Pairing and clustering lengths differ")
    grouped = np.zeros((weights.shape[1], matrix.shape[1]), dtype=np.float32)
    np.add.at(grouped, ix, matrix)
    return (weights @ grouped).astype(np.int32)


def ci(values):
    values = values[np.isfinite(values)]
    return dict(ci95=np.quantile(values, [.025, .975]).tolist() if len(values) else None,
                defined_draws=len(values))


def ratio(a, b):
    return np.divide(a, b, out=np.full(np.shape(a), np.nan), where=b != 0)


def exact_test(new_only, old_only, n):
    return None if not n else (float(binomtest(new_only, new_only+old_only).pvalue)
                               if new_only+old_only else 1.0)


def paired(new, baseline, draws, *, independent_units=True):
    if [r["id"] for r in new] != [r["id"] for r in baseline]:
        raise ValueError("Paired rows require identical ordered identities")
    n, d, k = flags(new).T.astype(bool)
    old_n, old_d, old_k = flags(baseline).T.astype(bool)
    comparable = n & old_n
    nd, nk, od, ok = (v & comparable for v in (d, k, old_d, old_k))
    common = nd & od
    comparison_columns = np.column_stack((comparable, nd, nk, od, ok, common, common & nk, common & ok))
    N, Dn, Kn, Do, Ko, Dc, Kcn, Kco = draw_totals(comparison_columns, draws).T
    gain, loss = int((common & nk & ~ok).sum()), int((common & ~nk & ok).sum())
    unconditional_gain, unconditional_loss = int((nk & ~ok).sum()), int((~nk & ok).sum())
    common_n = int(common.sum())
    both_n = int(comparable.sum())
    return {
        "paired_images": both_n, "excluded_missing_pair": len(new)-both_n,
        "common_D": common_n, "new_D_enter": int((nd & ~od).sum()), "old_D_exit": int((~nd & od).sum()),
        "events_among_enters": int((nd & ~od & nk).sum()), "events_among_exits": int((~nd & od & ok).sum()),
        "common_transitions": {"00": int((common & ~nk & ~ok).sum()), "01": gain, "10": loss,
                               "11": int((common & nk & ok).sum())},
        "common_rate_diff": (gain-loss)/common_n if common_n else None,
        "separate_D_rate_diff": float(nk.sum()/nd.sum() - ok.sum()/od.sum()) if nd.any() and od.any() else None,
        "difference_K_D": ci(ratio(Kn, Dn) - ratio(Ko, Do)),
        "difference_common_D": ci(ratio(Kcn-Kco, Dc)),
        "difference_D_N": ci(ratio(Dn-Do, N)),
        "difference_K_N": ci(ratio(Kn-Ko, N)),
        "mcnemar_exact_common_D": exact_test(gain, loss, common_n) if independent_units else None,
        "mcnemar_exact_K_N": exact_test(unconditional_gain, unconditional_loss, both_n) if independent_units else None,
        "mcnemar_exact_D_N": exact_test(int((nd & ~od).sum()), int((~nd & od).sum()), both_n)
        if independent_units else None,
    }
