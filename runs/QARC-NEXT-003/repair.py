"""Same-action-space L0 baselines, certified L1 projection, and M5 withdrawal."""
import argparse
from collections import defaultdict
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import linprog

from diagnose import (PROTOCOL, RUN, SCALE, EPS, TAUS, Scores, digest, dump, load,
                      read_rows, save_rows, seed_for)
from qarc_v2.exact import withdraw_enum
from qarc_v2.model import Problem
from qarc_v2.optimization import solve_l1
from qarc_v2.certificates import verify_l1


def finish(state, q, z, removed=()):
    q_display = sorted(set(q) - set(removed))
    edits = [v for v in q_display if z[v] != state.s[v]]
    return dict(status="feasible", edits=edits, removed=sorted(removed),
                disp=int(np.sum(np.abs(z[q_display] - state.s[q_display]))),
                displayed=[int(z[v]) for v in q_display])


def checked(state, q, edits, tau, removed=(), edited_value=None):
    lo, hi = state.bounds(q, edits, tau, withdrawn=removed)
    if edited_value is not None:
        lo[edits[0]] = hi[edits[0]] = edited_value
    z = state.g.witness(lo, hi)
    if z is None:
        return None
    if not state.g.verify(z, lo, hi):
        raise ArithmeticError("raw edge or bound check failed")
    return finish(state, q, z, removed)


def greedy(state, q, tau, confidence=False):
    q = set(q)
    start = time.perf_counter_ns()
    forced, conflicts = state.rules(q, tau)
    if forced is None:
        return dict(status="infeasible", us=(time.perf_counter_ns()-start)//1000)
    order = sorted(q, key=lambda v: (state.s[v], state.g.mids[v]))
    edits = set()
    half, _ = state.by_budget[tau]
    forced_gaps = {v: max(value for a, b in half if v in (a, b) and (a not in q or b not in q)
                         for value in [state.conflicts[a, b]-tau]) for v in forced}
    while True:
        uncovered = {edge: gap for edge, gap in conflicts.items() if not edits.intersection(edge)}
        uncovered.update({(v,): gap for v, gap in forced_gaps.items() if v not in edits})
        if not uncovered:
            break
        if confidence:
            edits.add(next(v for v in order if v not in edits))
        else:
            edge = min(uncovered, key=lambda e: (-uncovered[e], tuple(state.g.mids[v] for v in e)))
            choice = min(edge, key=lambda v: (-sum(v in e for e in uncovered), state.s[v], state.g.mids[v]))
            edits.add(choice)
    result = checked(state, q, edits, tau)
    if result is None:
        raise ArithmeticError("greedy release set predicted feasible but has no extension")
    result.update(released=sorted(edits), us=(time.perf_counter_ns()-start)//1000)
    return result


def extension_bounds(state, lo, hi):
    """Tighten variable intervals via all paths, leaving the original domains untouched."""
    graph = state.g
    lower, upper = lo.copy(), hi.copy()
    np.maximum.at(lower, graph.p, lo[graph.c] - graph.d)
    np.minimum.at(upper, graph.c, hi[graph.p] + graph.d)
    return lower, upper


def project(state, q, tau):
    """Project query values in L1; use bound and multiplier checks on exact integers."""
    start = time.perf_counter_ns()
    q = sorted(q)
    original = state.s[q]
    lo, hi = state.bounds(q, q, tau)
    lower, upper = extension_bounds(state, lo, hi)
    if np.any(lower > upper):
        return dict(status="infeasible", decision=["infeasible"]*2, us=(time.perf_counter_ns()-start)//1000)
    unchanged = checked(state, q, (), tau)
    if unchanged is not None:
        return dict(unchanged, status="optimal", lower=0, upper=0, dual=[],
                    decision=["within"]*2, us=(time.perf_counter_ns()-start)//1000)
    lq, uq = lower[q], upper[q]
    k = len(q)
    matrix, rhs, keys = [], [], []

    def add(left, right, value, key):
        r = [0]*(2*k)
        r[left], r[right] = 1, -1
        matrix.append(r)
        rhs.append(int(value))
        keys.append(key)

    for i, a in enumerate(q):
        for j, b in enumerate(q):
            if (a, b) in state.g.dist:
                add(j, i, state.g.dist[a, b], ("path", a, b))
        add(i, k+i, original[i], ("plus", a))
        add(k+i, i, original[i], ("signed_minus", a))
        matrix[-1][k+i], rhs[-1] = -1, -int(original[i])
    result = linprog([0]*k + [1]*k, A_ub=matrix, b_ub=np.array(rhs)/SCALE,
                     bounds=[(a/SCALE, b/SCALE) for a, b in zip(lq, uq)] + [(0, 1)]*k,
                     method="highs-ds", options={"time_limit": PROTOCOL["execution"]["projection_lp_limit_seconds"]})
    if not result.success:
        return dict(status="timeout" if result.status == 1 else "uncertain", solver_message=result.message,
                    decision=["uncertain"]*2, us=(time.perf_counter_ns()-start)//1000)
    base = np.unique(np.r_[lq, uq, original])
    max_steps = (k-1) * max((int(state.g.dist[a, b]//EPS) for a in q for b in q
                             if (a, b) in state.g.dist), default=0)
    candidates = np.ravel(base[:, None] + EPS * np.arange(-max_steps, max_steps+1))
    proposed = np.array([candidates[np.argmin(np.abs(candidates-x*SCALE))] for x in result.x[:k]])
    fill_low, fill_high = lo.copy(), hi.copy()
    fill_low[q], fill_high[q] = np.maximum(proposed, lq), np.minimum(proposed, uq)
    primal = None
    if np.all(fill_low <= fill_high):
        primal = state.g.witness(fill_low, fill_high)
    if primal is None:
        primal = state.g.witness(lo, hi)
    if primal is None or not state.g.verify(primal, lo, hi):
        raise ArithmeticError("projection primal failed full-graph verification")
    witness = finish(state, q, primal)
    multipliers = np.maximum(0, np.rint(-result.ineqlin.marginals)).astype(np.int64)
    residual = np.array([0]*k + [1]*k, dtype=np.int64) + multipliers @ np.array(matrix, dtype=np.int64)
    dual = -int(multipliers @ np.array(rhs, dtype=np.int64))
    dual += int(np.minimum(residual[:k]*lq, residual[:k]*uq).sum())
    dual += int(np.minimum(0, residual[k:]).sum())*SCALE
    dual = max(0, dual)
    objective = witness["disp"]
    if dual > objective:
        raise ArithmeticError("projection dual bound exceeds checked primal")
    delta = [15*SCALE//100, 30*SCALE//100]
    decisions = ["within" if objective <= d else "over" if dual > d else "uncertain" for d in delta]
    return dict(witness, status="optimal" if dual == objective else "uncertain", lower=dual, upper=objective,
                decision=decisions, dual=[[*key, int(v)] for key, v in zip(keys, multipliers) if v],
                us=(time.perf_counter_ns()-start)//1000)


def best_for_removed(state, q, removed, tau, delta):
    """Lexicographic M5 secondary objectives for delta=0 or delta=1."""
    original = checked(state, q, (), tau, removed)
    if original is not None or delta == 0:
        return original
    if delta != 1:
        raise ValueError("M5 secondary solver supports only 0 or 1 retained edit")
    candidates = []
    for v in set(q) - set(removed):
        lo, hi = state.bounds(q, (v,), tau, withdrawn=removed)
        lower, upper = extension_bounds(state, lo, hi)
        if np.any(lower > upper):
            continue
        target = np.clip(state.s[v], lower[v], upper[v])
        verified = checked(state, q, (v,), tau, removed, target)
        if verified is None or verified["edits"] != [v]:
            raise ArithmeticError("M5 optimal single-edit recovery failed")
        candidates.append(verified)
    return min(candidates, key=lambda x: (x["disp"], tuple(state.g.mids[i] for i in x["edits"])), default=None)


def d_and_k(row, legacy=False):
    singles = row["legacy_single" if legacy else "single"]
    joint = row["legacy" if legacy else "l0"]
    eligible = all(v is not None and v <= 1 for v in singles)
    return eligible, bool(eligible and (joint is None or joint > 1))


def m5(state, q, tau, i, iid):
    q = sorted(q, key=lambda v: state.g.mids[v])
    low = sorted(q, key=lambda v: (state.s[v], state.g.mids[v]))
    incident = {v: max((int(gap) for a, b, gap in zip(state.p, state.c, state.gap) if v in (a, b)),
                       default=0) for v in q}
    worst = sorted(q, key=lambda v: (-incident[v], state.s[v], state.g.mids[v]))
    rng = np.random.default_rng(seed_for(PROTOCOL["M5"]["random_seed"], iid, "M5"))
    draws = [rng.permutation(q).tolist() for _ in range(PROTOCOL["M5"]["random_repeats"])]
    by_delta = {}
    for delta in PROTOCOL["budgets"]["withdrawal_retained_edit_limits"]:
        start = time.perf_counter_ns()
        cache = {}

        def check(removed):
            key = tuple(sorted(removed))
            if key not in cache:
                cache[key] = best_for_removed(state, q, key, tau, delta)
            return cache[key]

        def prefix(order):
            return next((result for n in range(len(q)+1) if (result := check(order[:n])) is not None),
                        {"status": "infeasible"})

        best = {"status": "infeasible"}
        for n in range(len(q)+1):
            valid = [result for removed in combinations(q, n) if (result := check(removed)) is not None]
            if valid:
                best = min(valid, key=lambda x: (len(x["edits"]), x["disp"],
                           tuple(sorted(state.g.mids[v] for v in x["removed"])),
                           tuple(sorted(state.g.mids[v] for v in x["edits"]))))
                break
        by_delta[delta] = dict(exact=best, lowest=prefix(low), violation=prefix(worst),
                               random=[prefix(order) for order in draws], us=(time.perf_counter_ns()-start)//1000)
    return by_delta


def audit(state, r, baseline):
    tau, q = TAUS[r["t"]], r["q"]
    problem = Problem(state.g.reference, [Fraction(int(v), SCALE) for v in state.s], q, Fraction(tau, SCALE))
    result = solve_l1(problem, time_limit=2)
    compressed = baseline["projection"]
    archived = result.status
    if result.scores is None:
        if archived == "infeasible" and compressed["status"] != "infeasible":
            raise ArithmeticError("compressed projection disagrees on infeasibility")
        bounds = None
    else:
        report = verify_l1(problem, result.dual, scores=result.scores)
        if report.status == "invalid" or compressed["status"] == "infeasible":
            raise ArithmeticError("independent full L1 verifier failed")
        if "upper" in compressed and (Fraction(compressed["upper"], SCALE) < report.lower or
                                      Fraction(compressed["lower"], SCALE) > report.upper):
            raise ArithmeticError("compressed and full L1 certificate intervals do not overlap")
        bounds = [str(report.lower), str(report.upper)]
    m5_checks = {}
    if baseline["withdrawal"] is not None:
        for delta, result in baseline["withdrawal"].items():
            ref = withdraw_enum(problem, delta)
            observed = result["exact"]
            if (len(observed["removed"]) if observed["status"] == "feasible" else None) != ref.value:
                raise ArithmeticError("independent withdrawal enumeration differs")
            m5_checks[delta] = ref.status
    return dict(id=r["id"], model=r["model"], t=r["t"], l1_archived_status=archived,
                l1_archived_bounds=bounds, compressed_status=compressed["status"], m5=m5_checks)


def run(args):
    start = time.perf_counter()
    graph, ids, data, _, receipt = load(args.data)
    parent = json.loads((args.parent / "inputs.json").read_bytes())
    if receipt["inputs"] != parent["inputs"] or parent["protocol_sha256"] != digest(RUN / "protocol.json"):
        raise ValueError("top-k checkpoint inputs or protocol differ")
    args.out.mkdir(parents=True, exist_ok=True)
    audit_rows, failures, manifest = [], [], []
    parent_manifest = json.loads((args.parent / "runtime.json").read_bytes())["batches"]
    state_counts = defaultdict(int)
    for entry in parent_manifest:
        if time.perf_counter() - start > PROTOCOL["execution"]["wall_limit_seconds_per_run"]:
            raise TimeoutError("repair wall limit reached; completed checkpoints retained")
        path = args.parent / entry["file"]
        if digest(path) != entry["sha256"]:
            raise ValueError("top-k checkpoint content differs")
        output = args.out / path.name
        items = []
        cache = {}
        for r in read_rows(path):
            if r["family"] != "top" or r["k"] != PROTOCOL["query"]["primary_k"]:
                continue
            key = (r["model"], r["i"])
            if key not in cache:
                cache[key] = Scores(graph, data[key[0]][key[1]])
            state = cache[key]
            q, tau = r["q"], TAUS[r["t"]]
            try:
                results = dict(greedy=greedy(state, q, tau), confidence=greedy(state, q, tau, confidence=True),
                               projection=project(state, q, tau))
                exact = r["l0"]
                for solver, result in results.items():
                    if (result["status"] == "infeasible") != (exact is None):
                        raise ArithmeticError(f"{solver} disagrees with exact feasibility")
                    if "edits" in result and len(result["edits"]) < exact:
                        raise ArithmeticError(f"{solver} found fewer edits than exact L0")
                results["withdrawal"] = m5(state, q, tau, r["i"], r["id"]) if d_and_k(r)[1] or d_and_k(r, True)[1] else None
                signature = (r["model"], r["t"], exact, results["withdrawal"] is not None,
                             results["projection"]["status"])
                if state_counts[signature] < 2:
                    audit_rows.append(audit(state, r, results))
                    state_counts[signature] += 1
                items.append(dict(r, **results))
            except (ArithmeticError, ValueError) as exc:
                record = dict(r, error=str(exc))
                failures.append(record)
                items.append(record)
        save_rows(output, items)
        manifest.append(dict(file=output.name, bytes=output.stat().st_size, sha256=digest(output), rows=len(items)))
        print(f"repair {path.name} {len(items)} rows; wall {time.perf_counter()-start:.1f}s", flush=True)
    dump(args.out / "audit.json", dict(independent=audit_rows, failures=failures))
    import psutil
    dump(args.out / "runtime.json", dict(batches=manifest, seconds=time.perf_counter()-start,
                                        source_sha256=digest(Path(__file__)), protocol_sha256=parent["protocol_sha256"],
                                        peak_working_set_bytes=psutil.Process().memory_info().peak_wset))
    if failures:
        raise ArithmeticError(f"{len(failures)} repair checks failed; case records saved")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())
