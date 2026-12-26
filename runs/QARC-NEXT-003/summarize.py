"""Aggregate image-paired exploration, common-label M5 metrics, and plotting data."""
import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import time

import numpy as np

from diagnose import PROTOCOL, RUN, SCALE, digest, dump, load, read_rows
from repair import d_and_k


def wilson(k, n):
    if not n:
        return None
    p, z = k/n, 1.959963984540054
    center = (p + z*z/(2*n))/(1 + z*z/n)
    width = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/(1 + z*z/n)
    return [max(0., center-width), min(1., center+width)]


def rate(k, n):
    return dict(num=int(k), den=int(n), rate=k/n if n else None, wilson95=wilson(k, n))


def interval(draws):
    draws = np.asarray(draws)
    draws = draws[np.isfinite(draws)]
    return dict(ci95=np.quantile(draws, [.025, .975]).tolist() if len(draws) else None,
                defined_draws=len(draws))


def divide(n, d):
    return np.divide(n, d, out=np.full(np.shape(n), np.nan), where=d != 0)


def checked_rows(folder):
    receipt = json.loads((folder / "runtime.json").read_bytes())
    for file in receipt["batches"]:
        path = folder / file["file"]
        if digest(path) != file["sha256"]:
            raise ValueError(f"incorrect checkpoint SHA: {path}")
        yield from read_rows(path)


def event_view(rows, legacy=False):
    evaluated = [r for r in rows if r["status"] == "evaluated"]
    actions = [d_and_k(r, legacy) for r in evaluated]
    joint_col = "legacy" if legacy else "l0"
    eligible = [(r, k) for r, (d, k) in zip(evaluated, actions) if d]
    finite = [(r, k) for r, k in eligible if r[joint_col] is not None]
    d, k = len(eligible), sum(k for _, k in eligible)
    if any(r["k"] == 1 and k for r, k in eligible):
        raise ArithmeticError("k=1 produced a hidden event")
    return dict(N=len(evaluated), D=d, K=k, D_over_N=rate(d, len(evaluated)),
                inclusive=rate(k, d), finite_only=rate(sum(k for _, k in finite), len(finite)),
                all_joint_infeasible=sum(r[joint_col] is None for r in evaluated),
                conditional_joint_infeasible=d-len(finite), uncertain=0,
                antichain_share_of_K=rate(sum(r["antichain"] for r, k in eligible if k), k),
                statuses=dict(Counter(r["status"] for r in rows)))


def paired(rows, draws, other_rows=None):
    by_id = {r["i"]: r for r in (other_rows if other_rows is not None else rows) if r["status"] == "evaluated"}
    flags = np.zeros((3000, 4), dtype=np.uint8)
    for r in rows:
        i = r["i"]
        if r["status"] != "evaluated" or i not in by_id:
            continue
        flags[i, :2] = d_and_k(r)
        flags[i, 2:] = d_and_k(by_id[i], other_rows is None)
    nd, nk, od, ok = flags.T.astype(bool)
    both = nd & od
    p = flags[draws].sum(axis=1, dtype=np.int32)
    full = divide(p[:, 1], p[:, 0]) - divide(p[:, 3], p[:, 2])
    common = np.c_[both, both & nk, both & ok][draws].sum(axis=1, dtype=np.int32)
    out = dict(new_D_enter=int((nd & ~od).sum()), old_D_exit=int((od & ~nd).sum()), common_D=int(both.sum()),
               new_events_among_enters=int((nd & ~od & nk).sum()), old_events_among_exits=int((od & ~nd & ok).sum()),
               common_new_only_K=int((both & nk & ~ok).sum()), common_old_only_K=int((both & ~nk & ok).sum()),
               common_rate_diff=(int((both & nk).sum()) - int((both & ok).sum())) / int(both.sum()) if both.any() else None,
               difference_new_minus_comparator=interval(full),
               difference_common_D=interval(divide(common[:, 1] - common[:, 2], common[:, 0])))
    return out


def collect_diagnostic(inputs, fallback, seed):
    cells, bundles = defaultdict(list), defaultdict(dict)
    for folder in inputs:
        for r in checked_rows(folder):
            grouped = (r["model"], r["family"], r["k"])
            if r["status"] == "evaluated":
                cells[*grouped, r["t"]].append(r)
            else:
                for t in range(3):
                    cells[*grouped, t].append(r)
    output = []
    ids = sorted({r["i"] for group in cells.values() for r in group})
    rng = np.random.default_rng(seed)
    draws = rng.choice(ids, (PROTOCOL["bootstrap"]["draws"], len(ids)), replace=True)
    main_rows = []
    for (model, family, k, t), rows in sorted(cells.items()):
        if len({r["id"] for r in rows}) != len(rows):
            raise ValueError("duplicate image in a diagnostic cell")
        clean_rows = [r for r in rows if r["id"] not in fallback]
        evaluated = [r for r in rows if r["status"] == "evaluated"]
        main = event_view(rows)
        old = event_view(rows, True)
        diagnostics = dict(model=model, family=family, k=k, t=t, tau=PROTOCOL["budgets"]["tau"][t],
                           revised=main, legacy=old, without_thumbnails=event_view(clean_rows),
                           legacy_without_thumbnails=event_view(clean_rows, True),
                           A=dict(finite=sum(r["a2"] is not None for r in evaluated),
                                  infeasible=sum(r["a2"] is None for r in evaluated),
                                  within_tau=sum(r["a2"] is not None and r["a2"] <= 2*round(float(PROTOCOL["budgets"]["tau"][t])*SCALE)
                                                 for r in evaluated),
                                  positive_radius_tied_or_driven_by_query_free_component=sum(
                                      r["a_no_query_component"] for r in evaluated)))
        diagnostics["legacy_paired"] = paired(rows, draws)
        if diagnostics["legacy_paired"]["old_D_exit"] or diagnostics["legacy_paired"]["common_new_only_K"]:
            raise ArithmeticError("legacy monotonicity violated in paired outcomes")
        for r in evaluated:
            key = (r["id"], tuple(sorted(r["q"])))
            info = bundles[model, family, k].setdefault(key, [False, False, r["antichain"]])
            d, hidden = d_and_k(r)
            info[0] |= d
            info[1] |= hidden
            if family == "top" and k == 4:
                main_rows.append(r)
        output.append(diagnostics)
    totals = []
    for (model, family, k), keys in sorted(bundles.items()):
        values = list(keys.values())
        events = [x for x in output if (x["model"], x["family"], x["k"]) == (model, family, k)]
        positives = [x for x in values if x[1]]
        totals.append(dict(model=model, family=family, k=k, unique_images=len({key[0] for key in keys}),
                           unique_image_query_bundles=len(keys), D_unique=sum(x[0] for x in values),
                           K_unique=len(positives), K_events=sum(x["revised"]["K"] for x in events),
                           evaluations=sum(x["revised"]["N"] for x in events),
                           K_unique_antichain_share=rate(sum(x[2] for x in positives), len(positives))))
    cross = []
    for t in range(3):
        vit = cells.get(("vit", "top", 4, t))
        if vit:
            for model, family in (("rn50", "top"), ("siglip", "top"), ("siglip", "fixed_vit")):
                current = cells.get((model, family, 4, t))
                if current:
                    cross.append(dict(model=model, family=family, t=t, comparison="vit-top4",
                                      **paired(current, draws, vit)))
            own, fixed = cells.get(("siglip", "top", 4, t)), cells.get(("siglip", "fixed_vit", 4, t))
            if own and fixed:
                cross.append(dict(model="siglip", family="top", t=t, comparison="siglip-fixed-vit",
                                  **paired(own, draws, fixed)))
    return dict(cells=output, totals=totals, cross_model=cross, bootstrap_seed=seed,
                bootstrap_draws=len(draws)), main_rows, draws


def metric_counts(result, r, labels, scores):
    if result["status"] != "feasible":
        return None
    remaining = sorted(set(r["q"]) - set(result["removed"]))
    return dict(n_removed=len(result["removed"]), n_edits=len(result["edits"]),
                covered=bool(np.any(labels[r["i"], remaining] != -1)),
                display=dict(zip(remaining, result["displayed"])))


def measures(entries):
    if not entries:
        return dict(F1=None, micro_AP=None, macro_AP=None, AP_classes=0, TP=0, FP=0, FN=0, precision=None)
    matrix = np.array(entries, dtype=np.int64)
    truth, score, mid = matrix.T
    pred = score >= SCALE//2
    tp = int((pred & (truth == 1)).sum())
    fp = int((pred & (truth == 0)).sum())
    fn = int((~pred & (truth == 1)).sum())

    def ap(y, s):
        if not np.any(y == 1) or not np.any(y == 0):
            return None
        order = np.argsort(-s, kind="stable")
        ordered, ordered_scores = y[order], s[order]
        stops = np.r_[np.flatnonzero(np.diff(ordered_scores)), len(y)-1]
        positives = ordered.cumsum()[stops]
        return float(np.sum((positives / (stops+1)) * np.diff(np.r_[0, positives])) / positives[-1])

    ap_values = [ap(truth[mid == m], score[mid == m]) for m in np.unique(mid)]
    estimable = [x for x in ap_values if x is not None]
    return dict(F1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None, micro_AP=ap(truth, score),
                macro_AP=float(np.mean(estimable)) if estimable else None, AP_classes=len(estimable),
                TP=tp, FP=fp, FN=fn, precision=tp/(tp+fp) if tp+fp else None)


def m5_summary(rows, labels, scores, draws):
    runs = 50
    methods = ("exact", "lowest", "violation", "random")
    withdrawals = [r for r in rows if r["withdrawal"] is not None]
    output = []
    for delta in ("0", "1"):
        count = {key: Counter() for key in methods}
        per_image = {key: np.full(3000, np.nan) for key in methods}
        intersection = defaultdict(list)
        deterministic_known = defaultdict(list)
        bound = Counter()
        for r in withdrawals:
            raw = r["withdrawal"][delta]
            status = {method: [metric_counts(raw[method], r, labels, scores)] for method in methods[:-1]}
            status["random"] = [metric_counts(result, r, labels, scores) for result in raw["random"]]
            for method, cases in status.items():
                feasible = [case for case in cases if case is not None]
                c = count[method]
                c["evaluations"] += len(cases)
                c["feasible"] += len(feasible)
                c["infeasible"] += len(cases)-len(feasible)
                c["covered"] += sum(case["covered"] for case in feasible)
                c["removed"] += sum(case["n_removed"] for case in feasible)
                c["edits"] += sum(case["n_edits"] for case in feasible)
                if len(feasible) == len(cases):
                    per_image[method][r["i"]] = np.mean([case["n_removed"] for case in feasible])
            opt = status["exact"][0]
            if opt is not None and r["l0"] is not None:
                excess = opt["n_removed"] - max(0, r["l0"]-int(delta))
                if excess < 0:
                    raise ArithmeticError("M5 violates finite L0 lower bound")
                bound["equal" if excess == 0 else "strict"] += 1
            all_results = [case for cases in status.values() for case in cases]
            fixed_results = [status[method][0] for method in methods[:-1]]
            if all(case is not None for case in fixed_results):
                common_fixed = set.intersection(*(set(case["display"]) for case in fixed_results))
                for v in sorted(common_fixed):
                    label = int(labels[r["i"], v])
                    if label != -1:
                        deterministic_known["original"].append((label, int(scores[r["i"], v]), v))
                        for method, case in zip(methods[:-1], fixed_results):
                            deterministic_known[method].append((label, case["display"][v], v))
            if any(case is None for case in all_results):
                continue
            common = set.intersection(*(set(case["display"]) for case in all_results))
            for v in common:
                truth = int(labels[r["i"], v])
                if truth == -1:
                    continue
                intersection["orig"].append((truth, int(scores[r["i"], v]), v))
                for method, cases in status.items():
                    for repeat, case in enumerate(cases):
                        intersection[method, repeat].append((truth, case["display"][v], v))
        orig = intersection["orig"]
        summaries = {}
        for method, counter in count.items():
            value = dict(counter)
            n = counter["feasible"]
            value.update(mean_removed=counter["removed"]/n if n else None, mean_edits=counter["edits"]/n if n else None,
                         coverage_among_feasible=counter["covered"]/n if n else None)
            if method != "random":
                value["diagnostic_common_known"] = measures(intersection[method, 0])
            else:
                reps = [measures(intersection[method, i]) for i in range(runs)]
                random_measures = {}
                for key in reps[0]:
                    vals = [x[key] for x in reps if x[key] is not None]
                    random_measures[key] = float(np.mean(vals)) if vals else None
                value["diagnostic_common_known"] = random_measures
            if method != "exact":
                diff = per_image["exact"] - per_image[method]
                sampled = diff[draws]
                value["exact_minus_method_paired"] = dict(
                    common_feasible_bundles=int(np.isfinite(diff).sum()),
                    estimate=float(np.nanmean(diff)) if np.isfinite(diff).any() else None,
                    **interval(divide(np.nansum(sampled, axis=1), np.isfinite(sampled).sum(axis=1))))
            summaries[method] = value
        output.append(dict(delta=int(delta), union_hidden_K=len(withdrawals),
                           exact_lower_bound=dict(bound), methods=summaries,
                           common_known_pairs=len(orig), common_known_positive=sum(t == 1 for t, _, _ in orig),
                           common_known_negative=sum(t == 0 for t, _, _ in orig),
                           common_known_over_all_query_cells=len(orig)/(4*len(withdrawals)) if withdrawals else None,
                           raw_scores_common_known=measures(orig),
                           deterministic_common_known=dict(
                               pairs=len(deterministic_known["original"]),
                               positive=sum(t == 1 for t, _, _ in deterministic_known["original"]),
                               coverage=len(deterministic_known["original"])/(4*len(withdrawals)) if withdrawals else None,
                               metrics={name: measures(deterministic_known[name])
                                        for name in ("original", *methods[:-1])})))
    return output


def repair_summary(folder, labels, data, draws):
    groups = defaultdict(list)
    findings = []
    for r in checked_rows(folder):
        if "error" in r:
            findings.append(r)
            continue
        groups[r["model"], r["t"]].append(r)
    if findings:
        raise ArithmeticError(f"{len(findings)} repair exception rows included in input")
    result = []
    for (model, t), rows in sorted(groups.items()):
        stats = {}
        for name in ("greedy", "confidence", "projection"):
            status = Counter(r[name]["status"] for r in rows)
            feasible = [r for r in rows if "edits" in r[name]]
            edits = [len(r[name]["edits"]) for r in feasible]
            deltas = [len(r[name]["edits"]) - r["l0"] for r in feasible]
            gu = [r[name]["upper"]-r[name]["lower"] for r in rows if "upper" in r[name]]
            stats[name] = dict(status=dict(status), verified_feasible=len(feasible),
                               avg_edits=float(np.mean(edits)) if edits else None,
                               mean_display_L1=float(np.mean([r[name]["disp"]/SCALE for r in feasible])) if feasible else None,
                               equal_L0=sum(x==0 for x in deltas), more_than_L0=sum(x>0 for x in deltas),
                               within_edit_budget=sum(e <= 1 for e in edits),
                               max_l1_certificate_gap=max(gu)/SCALE if gu else None,
                               threshold_decisions=[dict(Counter(r[name]["decision"][i] for r in rows)) for i in (0,1)]
                               if name == "projection" else None,
                               median_solve_us=float(np.median([r[name]["us"] for r in rows])))
        result.append(dict(model=model, t=t, tau=PROTOCOL["budgets"]["tau"][t], N=len(rows),
                           exact_L0_distribution=dict(Counter(str(r["l0"]) for r in rows)), baseline=stats,
                           withdrawal=m5_summary(rows, labels, data[model], draws)))
    return result


def csv_summary(path, cells):
    with path.open("w", encoding="utf8", newline="") as stream:
        fields = ("model", "family", "k", "tau", "view", "N", "D", "K", "D/N", "K/D", "CI_low", "CI_high",
                  "finite_D", "finite_K", "joint_infeasible_in_D", "empty", "unmatched")
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(fields)
        for c in cells:
            for view in ("revised", "legacy", "without_thumbnails", "legacy_without_thumbnails"):
                cell = c[view]
                r = cell["inclusive"]
                writer.writerow([c[k] for k in fields[:4]] + [view, cell["N"], cell["D"], cell["K"],
                    cell["D_over_N"]["rate"], r["rate"], *(r["wilson95"] or (None,None)),
                    cell["finite_only"]["den"], cell["finite_only"]["num"], cell["conditional_joint_infeasible"],
                    cell["statuses"].get("empty", 0), cell["statuses"].get("unmatched", 0)])


def examples(main_rows, mids):
    groups = defaultdict(list)
    for r in main_rows:
        d, k = d_and_k(r)
        od, ok = d_and_k(r, True)
        tags = [name for name, flag in (("D_enter", d and not od), ("common_K_resolved", k != ok and d and od),
                 ("joint_infeasible_in_D", d and r["l0"] is None), ("A_query_free_component", r["a_no_query_component"])) if flag]
        for name in tags:
            if len(groups[r["model"], r["t"], name]) < 3:
                groups[r["model"], r["t"], name].append(dict(r, q_mid=[mids[i] for i in r["q"]],
                    edit_mids=[mids[i] for i in r["edits"]], legacy_edit_mids=[mids[i] for i in r["legacy_edits"]]))
    return {"/".join(map(str, key)): rows for key, rows in sorted(groups.items())}


def run(args):
    t0 = time.perf_counter()
    graph, _, data, labels, receipt = load(args.data)
    dirs = [args.full] + ([args.siglip] if args.siglip else [])
    diagnostic, cases, draws = collect_diagnostic(dirs, set(receipt["thumbnail_ids"]), PROTOCOL["bootstrap"]["seed"])
    baseline = repair_summary(args.repairs, labels, data, draws)
    args.out.mkdir(parents=True, exist_ok=True)
    dump(args.out / "diagnostic.json", diagnostic)
    dump(args.out / "baselines-m5.json", baseline)
    dump(args.out / "case-examples.json", examples(cases, graph.mids))
    csv_summary(args.out / "diagnostic.csv", diagnostic["cells"])
    print(f"Summarized {len(diagnostic['cells'])} diagnostic cells and {len(baseline)} repair cells in {time.perf_counter()-t0:.2f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for flag in ("data", "full", "siglip", "repairs", "out"):
        parser.add_argument(f"--{flag}", type=Path, required=flag != "siglip")
    run(parser.parse_args())
