"""Historical CPU replay of frozen scores. Results remain distinct from v2 experiments."""
import argparse
from collections import Counter
import csv
from dataclasses import replace
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from asset_preflight import digest, hierarchy, image_ids


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "archive/mechanism-20261225"))
from qarc_v2.certificates import verify_l1
from qarc_v2.exact import solve_l0_enum, withdraw_enum
from qarc_v2.model import Hierarchy, Problem, Solution
from qarc_v2.optimization import solve_l1


TAUS = ("0.15", "0.20", "0.30")
EPSILON = "0.10"
SCORES = {"vit": "scores601_crossfit_1000.npz", "rn50": "scores601_rn50_crossfit_1020.npz"}
DEGRADED = {"jpeg": ("m6_jpeg_crossfit.npz", "qfs"),
            "noise-blur": ("m6_noise_blur_crossfit.npz", "conds")}


def read_manifest(repo, ref):
    path = "paper-MAKE-E-L0/audit/round2/Audit-Baseline-SHA256.csv"
    raw = subprocess.check_output(["git", "-C", str(repo), "show", ref + ":" + path])
    return {Path(r["path"]).name: r["sha256"] for r in csv.DictReader(raw.decode("utf-8-sig").splitlines())
            if r["path"].startswith(("work/openimages_sample3000/", "work/papers/"))}


def require(path, manifest):
    if not path.is_file():
        raise ValueError(f"missing frozen asset: {path.name}")
    if digest(path) != manifest[path.name]:
        raise ValueError(f"frozen SHA-256 mismatch: {path.name}")
    return path


def load_scores(path, manifest):
    # The exact B5 hash must be authenticated before reading known object arrays.
    with np.load(require(path, manifest), allow_pickle=True) as data:
        scores = data["scores"]
        ids = tuple(map(str, data["ids"]))
        mids = tuple(map(str, data["mids"]))
        names = tuple(map(str, data["names"]))
        levels = {key: list(map(str, data[key])) for key in ("qfs", "conds") if key in data.files}
    if len(ids) != 3000 or len(set(ids)) != 3000 or len(mids) != 601 or len(set(mids)) != 601:
        raise ValueError("expected frozen dimensions and unique IDs/MIDs")
    if scores.shape[-2:] != (3000, 601) or len(names) != 601:
        raise ValueError("inconsistent score matrix dimensions")
    if not np.isfinite(scores).all() or np.min(scores) < 0 or np.max(scores) > 1:
        raise ValueError("scores must be finite and normalized")
    return scores, ids, mids, names, levels


def legacy_withdrawal(problem, delta):
    for n in range(len(problem.query) + 1):
        for removed in combinations(sorted(problem.query), n):
            p = replace(problem, query=problem.query.difference(removed))
            sol = solve_l0_enum(p, legacy=True)
            if sol.value is not None and sol.value <= delta:
                return replace(sol, value=n, withdrawn=removed)
    return Solution("infeasible")


def summary(solution):
    return dict(status=solution.status, value=solution.value, changed=solution.changed,
                withdrawn=solution.withdrawn)


def compare(problem, delta, withdrawals):
    old = solve_l0_enum(problem, legacy=True)
    corrected = solve_l0_enum(problem)
    singles = []
    for q in sorted(problem.query):
        one = replace(problem, query=(q,))
        singles.append(dict(q=q, old=summary(solve_l0_enum(one, legacy=True)),
                            corrected=summary(solve_l0_enum(one))))
    result = {}
    for key, sol in (("old", old), ("corrected", corrected)):
        eligible = all(s[key]["value"] is not None and s[key]["value"] <= delta for s in singles)
        hidden = eligible and (sol.value is None or sol.value > delta)
        evidence = result[key] = dict(**summary(sol), eligible=eligible, hidden=hidden)
        if withdrawals:
            solve = legacy_withdrawal if key == "old" else withdraw_enum
            evidence["strict_withdrawal"] = summary(solve(problem, 0))
            evidence["budgeted_withdrawal"] = summary(solve(problem, delta))
    if result["old"]["eligible"] and not result["corrected"]["eligible"]:
        raise ArithmeticError("exact old eligibility must imply corrected eligibility")
    if result["old"]["eligible"] and result["corrected"]["hidden"] and not result["old"]["hidden"]:
        raise ArithmeticError("new-only hidden event cannot occur on shared denominator")
    return dict(result, singles=singles)


def old_certificate(problem, query_order, event):
    """Map positional frozen supports to named rows and independently bound the objective."""
    qset = set(query_order)
    n = problem.graph.n
    keys = [("edge", p, c) for p, c, _ in problem.graph.edges]
    keys += [None] * (2 * (n - len(qset)))
    for q in qset:
        keys.extend((("plus", q), ("minus", q)))
    keys += [None] * (4 * n)
    support = []
    seen = set()
    for position, multiplier in event["support"]:
        if type(position) is not int or not 0 <= position < len(keys) or position in seen:
            return dict(decision="invalid", reason="invalid or repeated row index")
        seen.add(position)
        try:
            lam = Fraction(str(multiplier))
        except (ValueError, ZeroDivisionError):
            return dict(decision="invalid", reason="invalid multiplier")
        if lam < 0:
            return dict(decision="invalid", reason="negative multiplier")
        if keys[position] is not None:
            support.append((keys[position], lam))
    # Omitted box rows are enforced by the verifier's intrinsic variable domains.
    candidate = solve_l1(problem)
    verdict = verify_l1(problem, support, scores=candidate.scores, delta=event["delta"])
    return dict(decision=verdict.decision, status=verdict.status, lower=verdict.lower,
                upper=verdict.upper, reoptimized_status=candidate.status)


def run(opts):
    manifest = read_manifest(opts.upstream, opts.ref)
    pos = require(opts.sample_dir / "selected_3000.csv", manifest)
    frozen_ids = image_ids(pos)
    graph_file = require(opts.papers / "bbox_labels_600_hierarchy.json", manifest)
    class_file = require(opts.papers / "class-descriptions-boxable.csv", manifest)
    with class_file.open(encoding="utf-8-sig", newline="") as stream:
        vocabulary = dict(csv.reader(stream))
    if len(frozen_ids) != 3000 or len(set(frozen_ids)) != 3000:
        raise ValueError("frozen image index is not 3,000 unique IDs")
    backbone = opts.track if opts.track in SCORES else "vit"
    clean, ids, mids, names, _ = load_scores(opts.sample_dir / SCORES[backbone], manifest)
    if clean.ndim != 2 or set(ids) != set(frozen_ids) or set(mids) != set(vocabulary):
        raise ValueError("clean rows or class IDs do not match the frozen index")
    if any(vocabulary[mid] != name for mid, name in zip(mids, names)):
        raise ValueError("score class names do not match the frozen MID mapping")
    edge_mids, graph_stats = hierarchy(graph_file, set(mids))
    index = {mid: i for i, mid in enumerate(mids)}
    graph = Hierarchy(len(mids), [(index[p], index[c], EPSILON) for p, c in edge_mids])
    if opts.track == "l1-certificates":
        cert = require(opts.sample_dir / "m4_l1_certificates.json", manifest)
        if len(set(names)) != len(names):
            raise ValueError("historical name-indexed certificate cannot be mapped uniquely")
        name_to_i = {name: i for i, name in enumerate(names)}
        receipts = []
        for event in json.loads(cert.read_bytes()):
            i = event["image_index"]
            if type(i) is not int or not 0 <= i < len(ids) or ids[i] != event["image_id"]:
                raise ValueError("historical certificate row and image ID disagree")
            q = [name_to_i[name] for name in event["Q_names"]]
            p = Problem(graph, tuple(map(float, clean[i])), q, event["tau"])
            receipts.append(dict(frozen_row=i, tau=event["tau"], **old_certificate(p, q, event)))
        result = dict(certificates=receipts, decisions=dict(Counter(r["decision"] for r in receipts)))
    else:
        conditions = [("clean", clean)]
        if opts.track in DEGRADED:
            filename, field = DEGRADED[opts.track]
            variants, variant_ids, variant_mids, variant_names, levels = load_scores(opts.sample_dir / filename, manifest)
            if (ids, mids, names) != (variant_ids, variant_mids, variant_names):
                raise ValueError("degraded rows or columns are not aligned with clean score order")
            if variants.ndim != 3 or len(variants) != len(levels[field]):
                raise ValueError("degradation level count mismatch")
            conditions = list(zip(levels[field], variants))
        opts.out.mkdir(parents=True, exist_ok=False)
        result = {}
        with (opts.out / "per-row.jsonl").open("x", encoding="utf-8", newline="\n") as output:
            for condition, matrix in conditions:
                for mode in (("own", "fixed-clean") if opts.track in DEGRADED else ("clean",)):
                    query_base = clean if mode == "fixed-clean" else matrix
                    queries = np.argsort(-query_base, axis=1)[:, :4]
                    for tau in TAUS:
                        counts = Counter()
                        for i, (score, q) in enumerate(zip(matrix, queries)):
                            p = Problem(graph, tuple(map(float, score)), tuple(map(int, q)), tau)
                            cmp = compare(p, 1, opts.track == "withdrawal")
                            a, b = cmp["old"], cmp["corrected"]
                            counts.update(images=1, old_D=int(a["eligible"]), old_K=int(a["hidden"]),
                                          corrected_D=int(b["eligible"]), corrected_K=int(b["hidden"]),
                                          entered_D=int(not a["eligible"] and b["eligible"]),
                                          left_D=int(a["eligible"] and not b["eligible"]),
                                          common_D=int(a["eligible"] and b["eligible"]),
                                          common_event_lost=int(a["eligible"] and b["eligible"]
                                                                and a["hidden"] and not b["hidden"]),
                                          common_event_gained=int(a["eligible"] and b["eligible"]
                                                                  and b["hidden"] and not a["hidden"]),
                                          old_joint_infeasible=int(a["status"] == "infeasible"),
                                          corrected_joint_infeasible=int(b["status"] == "infeasible"))
                            row = dict(frozen_row=i, condition=condition, mode=mode, tau=tau,
                                       query=p.query, **cmp)
                            output.write(json.dumps(row, default=encode) + "\n")
                        result[f"{condition}/{mode}/{tau}"] = dict(counts)
    if opts.track == "l1-certificates":
        opts.out.mkdir(parents=True, exist_ok=False)
    report = dict(track=opts.track, mode="historical_frozen_replay", graph=graph_stats,
                  upstream=opts.ref, model=backbone, epsilon=EPSILON, body=result)
    with (opts.out / "summary.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, default=encode, indent=2)
        stream.write("\n")


def encode(value):
    if isinstance(value, Fraction):
        return str(value)
    if isinstance(value, frozenset):
        return sorted(value)
    raise TypeError(type(value).__name__)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--upstream", type=Path, required=True)
    cli.add_argument("--ref", required=True)
    cli.add_argument("--sample-dir", type=Path, required=True)
    cli.add_argument("--papers", type=Path, required=True)
    cli.add_argument("--track", choices=(*SCORES, *DEGRADED, "withdrawal", "l1-certificates"),
                     required=True)
    cli.add_argument("--out", type=Path, required=True)
    try:
        run(cli.parse_args())
    except ValueError as exc:
        cli.exit(2, f"blocked: {exc}\n")
