"""CPU synthetic validation with exact case receipts and reproducible inputs."""
import argparse
from collections import Counter
from dataclasses import asdict, replace
from fractions import Fraction
import itertools
import json
import os
from pathlib import Path
import platform
import random
import sys
from time import perf_counter
import traceback

import numpy as np
import scipy
from scipy.optimize import linprog

from qarc_v2.certificates import primal_ok, verify_l0, verify_l1
from qarc_v2.decomposition import decompose, decompose_withdrawal
from qarc_v2.exact import path_conflict, solve_a, solve_antichain, solve_l0_enum, withdraw_enum
from qarc_v2.matching import select_antichain, solve_l0_matching, withdraw_matching
from qarc_v2.model import Hierarchy, Problem, Solution, ZERO
from qarc_v2.optimization import solve_l1, solve_milp


def serialize(val):
    if isinstance(val, Fraction):
        return str(val)
    if isinstance(val, (set, frozenset)):
        return sorted(val)
    raise TypeError(type(val))


def make_problem(scores, edges, query, tau, pinned=()):
    return Problem(Hierarchy(len(scores), edges), scores, query, tau, pinned)


def generate(rng, i, config):
    family = config["families"][i % len(config["families"])]
    n = rng.randrange(4, 12)
    candidates = list(itertools.combinations(range(n), 2))
    if family == "tree":
        edges = [(rng.randrange(v), v) for v in range(1, n)]
    elif family == "forest":
        edges = [(rng.randrange(v), v) for v in range(1, n) if rng.random() < .53]
    elif family == "dag":
        rate = rng.choice([.12, .38, .72])
        edges = [(a, b) for a, b in candidates if rng.random() < rate]
    elif family == "diamond":
        edges = [(0, 1), (0, 2), (1, 3), (2, 3)]
        edges.extend((a, b) for a, b in candidates if b >= 4 and rng.random() < .2)
    elif family == "shared_ancestor":
        edges = [(0, v) for v in range(1, n)]
    elif family == "shared_descendant":
        edges = [(v, n - 1) for v in range(n - 1)]
    elif family == "chain":
        edges = [(v, v + 1) for v in range(n - 1)]
    elif family == "disconnected":
        edges = [(a, b) for a, b in candidates if (a < n // 2) == (b < n // 2)
                 and rng.random() < .5]
    elif family == "antichain":
        edges = [(a, b) for a in range(n // 2) for b in range(n // 2, n) if rng.random() < .45]
    else:
        edges = []
    k = min(n, rng.choice(config["sizes"]))
    if family in {"shared_ancestor", "shared_descendant", "antichain"}:
        pool = {"shared_ancestor": range(1, n), "shared_descendant": range(n - 1),
                "antichain": range(n // 2, n)}[family]
        query = rng.sample(pool, min(k, len(pool)))
    elif family == "disconnected":
        query = rng.sample(range(n // 2), min(k, n // 2))
    else:
        query = rng.sample(range(n), k)
    perm = rng.sample(range(n), n)
    weights = [Fraction(0), Fraction(1, 40), Fraction(1, 10), Fraction(1, 5), Fraction(1, 3)]
    edges = [(perm[a], perm[b], rng.choice(weights)) for a, b in edges]
    scores = [Fraction(rng.choice([0, 100, rng.randrange(101)]), 100) for _ in range(n)]
    query = {perm[v] for v in query}
    pinned = {rng.choice(sorted(set(range(n)) - query))} if i % 7 == 0 and len(query) < n else set()
    tau = rng.choice(config["background_budgets"])
    return family, make_problem(scores, edges, query, tau, pinned)


def floyd(graph):
    distances = [[None] * graph.n for _ in range(graph.n)]
    for i in range(graph.n):
        distances[i][i] = ZERO
    for p, c, tol in graph.edges:
        distances[p][c] = tol
    for k in range(graph.n):
        for a in range(graph.n):
            if distances[a][k] is None:
                continue
            for b in range(graph.n):
                if distances[k][b] is not None:
                    candidate = distances[a][k] + distances[k][b]
                    if distances[a][b] is None or distances[a][b] > candidate:
                        distances[a][b] = candidate
    return distances


def radius_lp(problem):
    n = problem.graph.n
    fixed = problem.query | problem.pinned
    rows, rhs = [], []
    for parent, child, edge_tol in problem.graph.edges:
        row = [0] * (n + 1)
        row[child] = 1
        row[parent] = -1
        rows.append(row)
        rhs.append(float(edge_tol))
    for i, c in enumerate(problem.scores):
        if i not in fixed:
            for sign in [1, -1]:
                row = [0] * (n + 1)
                row[i], row[-1] = sign, -1
                rows.append(row)
                rhs.append(float(c) * sign)
    bounds = [(float(c), float(c)) if i in fixed else (0, 1)
              for i, c in enumerate(problem.scores)] + [(0, 1)]
    result = linprog([0] * n + [1], A_ub=rows or None, b_ub=rhs or None, bounds=bounds,
                     method="highs")
    assert result.status in {0, 2}, result.message
    return result.fun if result.success else None


def grid_l1(problem, scale=4):
    best = None
    for z in itertools.product(range(scale + 1), repeat=problem.graph.n):
        if any(z[c] - z[p] > w * scale for p, c, w in problem.graph.edges):
            continue
        if any(z[v] != problem.scores[v] * scale for v in problem.pinned):
            continue
        if any(abs(z[v] - problem.scores[v] * scale) > problem.tau * scale
               for v in range(problem.graph.n) if v not in problem.query | problem.pinned):
            continue
        val = sum(abs(z[q] - problem.scores[q] * scale) for q in problem.query) / scale
        best = val if best is None else min(val, best)
    return best


def check_case(p, deltas, stats, *, l1_grid=False):
    details = {}
    distances = floyd(p.graph)
    for i in range(p.graph.n):
        assert p.graph.distances(i) == {j: d for j, d in enumerate(distances[i]) if d is not None}
    maximum = select_antichain(p.graph, len(p.query), candidates=p.query)
    assert (maximum is not None) == all(distances[a][b] is None
                                       for a, b in itertools.permutations(p.query, 2))
    a = solve_a(p)
    kappa, pair = path_conflict(p)
    expected_a = radius_lp(p)
    assert (a.status == "infeasible") == (expected_a is None) == (kappa > 0)
    assert a.value == decompose(p, solve_a, objective="a").value
    for a_node, b_node in itertools.product(p.query | p.pinned, repeat=2):
        d = distances[a_node][b_node]
        if d is not None:
            assert kappa >= p.scores[b_node] - p.scores[a_node] - d
    if pair:
        u, v, distance = pair
        assert kappa == p.scores[v] - p.scores[u] - distance == p.scores[v] - p.scores[u] - distances[u][v]
    if a.status == "optimal":
        assert abs(float(a.value) - expected_a) < 1e-8
        assert primal_ok(p, a.scores, quantity="a", radius=a.value)
        assert max((abs(a.scores[v] - p.scores[v]) for v in range(p.graph.n)
                    if v not in p.query | p.pinned), default=ZERO) == a.value
        if p.query:
            singles = [solve_a(replace(p, query={q})) for q in p.query]
            assert all(item.status == "optimal" for item in singles)
            assert a.value == max(item.value for item in singles)
            stats["a_singleton_max"] += 1
    details["a"] = dict(exact=asdict(a), conflict=kappa, conflict_pair=pair, lp=expected_a)
    stats["a_lp"] += 1

    l0 = solve_l0_enum(p)
    match = solve_l0_matching(p)
    mip = solve_milp(p)
    merged = decompose(p, solve_l0_matching, objective="l0")
    assert l0.status == match.status == merged.status
    assert l0.value == match.value == mip.value == merged.value
    assert mip.status in {"reference_optimal", "reference_infeasible", "infeasible"}, mip
    for candidate in [l0, match, merged, replace(mip, status=l0.status)]:
        assert verify_l0(p, candidate), candidate
        stats["l0_independent_checks"] += 1
    stats[f"l0_{l0.status}"] += 1
    details["l0"] = dict(enum=asdict(l0), matching=asdict(match), milp=asdict(mip), components=asdict(merged))

    l1 = solve_l1(p)
    l1_split = decompose(p, solve_l1, objective="l1")
    assert l1.status == l1_split.status == l0.status, (l1, l1_split, l0)
    assert l1.value == l1_split.value
    if l1.status == "optimal":
        for candidate in [l1, l1_split]:
            proof = verify_l1(p, candidate.dual, scores=candidate.scores, delta=candidate.value)
            assert proof.status == "optimal" and proof.lower == proof.upper == candidate.value
            assert proof.decision == "within_budget"
            stats["l1_exact_certificates"] += 1
        assert (l0.value == 0) == (l1.value == 0)
    assert (l0.value == 0) == (a.value is not None and a.value <= p.tau)
    if l1_grid:
        grid_value = grid_l1(p)
        assert grid_value == l1.value
        stats["l1_independent_grid"] += 1
    details["l1"] = dict(lp=asdict(l1), components=asdict(l1_split))

    analytical = solve_antichain(p)
    antichain = all(distances[a][b] is None for a, b in itertools.permutations(p.query, 2))
    assert antichain == (analytical.status != "unsupported")
    if antichain:
        assert analytical.status == l1.status and analytical.value == l1.value
        antichain_l0 = solve_antichain(p, objective="l0")
        assert antichain_l0.value == l0.value and verify_l0(p, antichain_l0)
        stats["antichain_l0_l1_agreement"] += 1
        if analytical.scores is not None:
            assert primal_ok(p, analytical.scores, analytical.changed, quantity="l1")
            singles = [solve_l1(replace(p, query={q})) for q in p.query]
            if singles and all(item.value is not None for item in singles):
                assert sum(item.value for item in singles) == analytical.value
                assert (analytical.value > max(item.value for item in singles)) == (
                    sum(item.value > 0 for item in singles) >= 2)
                stats["antichain_singleton_sum"] += 1
    details["antichain"] = asdict(analytical)

    old = solve_l0_enum(p, legacy=True)
    if old.value is not None:
        assert l0.value is not None and old.value >= l0.value
    old_single = [solve_l0_enum(replace(p, query={q}), legacy=True).value for q in sorted(p.query)]
    new_single = [solve_l0_matching(replace(p, query={q})).value for q in sorted(p.query)]
    old_den = all(v is not None and v <= 1 for v in old_single)
    new_den = all(v is not None and v <= 1 for v in new_single)
    assert not old_den or new_den
    old_hidden = old_den and (old.value is None or old.value > 1)
    new_hidden = new_den and (l0.value is None or l0.value > 1)
    for flag, name in [(old_den, "old_den"), (new_den, "new_den"), (old_hidden, "old_hidden"),
                       (new_hidden, "new_hidden"), (old_hidden and not new_hidden, "old_only_event"),
                       (new_hidden and not old_hidden, "new_only_event"),
                       (new_den and not old_den, "new_only_den")]:
        stats[name] += int(flag)
    details["old_new"] = dict(legacy=asdict(old), legacy_single=old_single, corrected_single=new_single,
                              legacy_den=old_den, corrected_den=new_den, legacy_hidden=old_hidden,
                              corrected_hidden=new_hidden)

    withdrawals = {}
    for d in sorted(set(deltas)):
        independent = withdraw_enum(p, d)
        candidate = withdraw_matching(p, d)
        milp = solve_milp(p, delta=d)
        components = decompose_withdrawal(p, withdraw_matching, d)
        assert independent.status == candidate.status == components.status
        assert independent.value == candidate.value == milp.value == components.value
        assert milp.status in {"reference_optimal", "reference_infeasible", "infeasible"}, milp
        for sol in [independent, candidate, components, replace(milp, status=candidate.status)]:
            assert verify_l0(p, sol, delta=d), sol
            stats["withdrawal_independent_checks"] += 1
        stats[f"withdrawal_delta_{d}_{candidate.status}"] += 1
        if candidate.value is not None:
            assert l0.value is not None and candidate.value >= max(0, l0.value - d)
            stats["withdrawal_lower_bound"] += 1
            stats["withdrawal_lower_bound_nontight"] += int(candidate.value > max(0, l0.value - d))
        if new_single and all(v is not None and v <= d for v in new_single):
            assert candidate.value is not None and candidate.value <= len(p.query) - 1
            stats["withdrawal_singleton_upper_bound"] += 1
        withdrawals[d] = dict(enum=asdict(independent), matching=asdict(candidate), milp=asdict(milp),
                              components=asdict(components))
    details["withdrawal"] = withdrawals
    return details


def named_cases():
    return {
        "four_node_star": make_problem([".40", ".80", ".78", ".76"],
                                       [(0, 1, ".1"), (0, 2, ".1"), (0, 3, ".1")], range(4), ".2"),
        "nonmonotone_withdrawal": make_problem([0, 1], [(0, 1, 0)], [0, 1], ".1"),
        "unanchored_component": make_problem([".5", ".5", 0, 1], [(0, 1, 0), (2, 3, 0)], [0], ".5"),
        "unanchored_infeasible": make_problem([".5", ".5", 0, 1], [(0, 1, 0), (2, 3, 0)], [0], ".49"),
        "two_gap_shared_ancestor": make_problem([0, 1, 1], [(0, 1, 0), (0, 2, 0)], [1, 2], ".5"),
        "two_gap_shared_descendant": make_problem([0, 0, 1], [(0, 2, 0), (1, 2, 0)], [0, 1], ".5"),
        "diamond_weighted_zero": make_problem([0, 0, 0, 1],
                                              [(0, 1, ".2"), (0, 2, 0), (1, 3, ".2"), (2, 3, ".1")],
                                              [0, 3], ".5"),
        "conditional_denominator_entry": make_problem([0, 1], [(0, 1, 0)], [1], ".1"),
        "corrected_only_hidden": make_problem([".55", ".30", ".70", ".45"],
                                              [(0, 1, 0), (1, 2, 0), (2, 3, 0)], [1, 2], ".1"),
        "conditional_withdrawal_lower_slack": make_problem(
            [".25", 1, ".5", 1],
            [(0, 1, ".25"), (0, 2, ".25"), (1, 2, ".25"), (1, 3, ".5"), (2, 3, 0)],
            range(4), ".25"),
        "half_relaxed_candidate_box": make_problem([0, 1], [(0, 1, 0)], [0, 1], ".5"),
        "permanent_anchor": make_problem([".5", ".75"], [(0, 1, ".1")], [1], 0, [0]),
        "empty_graph": make_problem([], [], [], ".1"),
        "empty_query_infeasible": make_problem([0, 1], [(0, 1, 0)], [], 0),
        "shadowed_parallel_edge": make_problem([0, 1], [(0, 1, 1), (0, 1, 0)], [1], ".5"),
    }


def adversarial(seed):
    rng = random.Random(seed)
    star = named_cases()["four_node_star"]
    optimum = solve_l0_matching(star)
    strict = withdraw_matching(star, 0)
    budgeted = withdraw_matching(star, 1)
    assert optimum.value == 1 and strict.value == 4 and budgeted.value == 0
    q_growth = make_problem([".2", ".8", ".9"], [(0, 1, 0), (0, 2, 0)], [1, 2], ".1")
    q_all = replace(q_growth, query=range(3))
    assert solve_l0_matching(q_growth).value == 2 and solve_l0_matching(q_all).value == 1
    entry = named_cases()["corrected_only_hidden"]
    assert solve_l0_enum(entry, legacy=True).status == "infeasible"
    assert solve_l0_matching(entry).value == 2
    assert all(solve_l0_matching(replace(entry, query={q})).value == 1 for q in entry.query)
    slack = named_cases()["conditional_withdrawal_lower_slack"]
    assert solve_l0_matching(slack).value == withdraw_matching(slack, 1).value == 2
    assert all(solve_l0_matching(replace(slack, query={q})).value in {0, 1} for q in slack.query)
    invented = {
        "wrong_cardinality": replace(optimum, value=2),
        "boolean_cardinality": replace(optimum, value=True),
        "out_of_range_score": replace(optimum, scores=(2, *optimum.scores[1:])),
        "omitted_edit": replace(optimum, changed=()),
        "changed_unlisted_anchor": replace(optimum, scores=(1, 1, *optimum.scores[2:])),
        "falsely_infeasible": Solution("infeasible"),
        "feasible_but_nonminimum": replace(optimum, value=2, changed=(0, 1),
                                           scores=(1, 1, *optimum.scores[2:])),
        "bad_withdrawal_membership": replace(strict, withdrawn=(0, 1, 2, 99)),
        "duplicate_withdrawal": replace(strict, withdrawn=(0, 0, 2, 3)),
        "wrong_delta": budgeted,
    }
    for name, solution in invented.items():
        delta = 0 if name in {"bad_withdrawal_membership", "duplicate_withdrawal", "wrong_delta"} else None
        assert not verify_l0(star, solution, delta=delta), name

    p = named_cases()["permanent_anchor"]
    l1 = solve_l1(p)
    forged = ((("edge", 0, 1), "1"), (("minus", 1), "1.0000005"))
    exact = verify_l1(p, l1.dual, scores=l1.scores, delta=".15")
    over = verify_l1(p, l1.dual, delta=".14999999999999999999")
    correction = verify_l1(p, forged, delta=".15")
    assert exact.lower == Fraction(".15") and exact.decision == "within_budget"
    assert over.decision == "over_budget"
    assert correction.lower <= Fraction(".15") and correction.decision == "uncertain"
    bad_duals = {
        "negative_multiplier": ((("minus", 1), "-.00000000001"),),
        "wrong_edge": ((("edge", 1, 0), "1"),),
        "duplicate_row": ((("minus", 1), "1"), (("minus", 1), "1")),
        "nonfinite_multiplier": ((("minus", 1), "nan"),),
        "unknown_label": ((("plus", 0), 1),),
    }
    for name, dual in bad_duals.items():
        assert verify_l1(p, dual).status == "invalid", name
    assert verify_l1(p, l1.dual, scores=[".5", ".600000000001"]).status == "invalid"

    hazard = named_cases()["half_relaxed_candidate_box"]
    assert withdraw_matching(hazard, 0).value == 2
    decimal = make_problem([0, "0.000000000000000001"], [(0, 1, 0)], [1], 0, [0])
    near = solve_l1(decimal)
    decision = verify_l1(decimal, ((("edge", 0, 1), 1), (("minus", 1), 1)),
                         scores=[0, 0], delta=0)
    assert decision.status == "optimal" and decision.decision == "over_budget"
    assert near.status in {"optimal", "uncertain"} and near.value == Fraction(1, 10**18)
    if near.status == "optimal":
        assert near.lower == near.value
    assert solve_a(decimal).status == "infeasible"

    heavy = make_problem([str(rng.randrange(101) / 100) for _ in range(120)],
                         [(i, j, 0) for i in range(120) for j in range(i + 1, 120)
                          if rng.random() < .15], range(100), ".15")
    limit = solve_milp(heavy, delta=2, time_limit=0)
    assert limit.status == "limit", limit
    invalid = [
        lambda: make_problem([0, 0], [(0, 1, 0), (1, 0, 0)], [], 0),
        lambda: make_problem([0, 0], [(0, 1, "-.1")], [], 0),
        lambda: make_problem(["inf"], [], [], 0),
        lambda: make_problem([0], [], [0, 0], 0),
        lambda: make_problem([0], [], [0], 0, [0]),
        lambda: withdraw_matching(star, -1),
        lambda: star.roles({0}, {0}),
    ]
    for function in invalid:
        try:
            function()
        except ValueError:
            continue
        raise AssertionError("invalid input accepted")
    return dict(l0_rejected=sorted(invented), l1_rejected=sorted(bad_duals) + ["invalid_primal"],
                true_certificate=asdict(exact), boundary_above=asdict(over),
                forged_corrected=asdict(correction), near_boundary=asdict(near),
                near_exact_certificate=asdict(decision), time_limit=asdict(limit),
                invalid_inputs=len(invalid), half_relaxed_required_withdrawals=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("experiment_config.json"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    total, failed, stats, families = 0, 0, Counter(), Counter()
    results = args.out / "cases.jsonl"
    with results.open("x", encoding="utf-8", buffering=1) as raw:
        def record(seed, family, i, problem, deltas, grid=False):
            nonlocal total, failed
            total += 1
            families[family] += 1
            row = dict(seed=seed, case=i, family=family, input=asdict(problem), deltas=deltas)
            try:
                row["result"] = check_case(problem, deltas, stats, l1_grid=grid)
                row["status"] = "pass"
            except (AssertionError, ArithmeticError, ValueError):
                failed += 1
                row["status"] = "fail"
                row["failure"] = traceback.format_exc()
                print(f"FAILED {seed} {family} {i}: {row['failure']}", flush=True)
            raw.write(json.dumps(row, default=serialize, ensure_ascii=False) + "\n")

        for i, (name, problem) in enumerate(named_cases().items()):
            record(None, name, i, problem, [0, 1, 2, 4])
        seed_list = config["seeds"][:1] if args.smoke else config["seeds"]
        for seed in seed_list:
            rng = random.Random(seed)
            for i in range(20 if args.smoke else config["cases_per_seed"]):
                family, problem = generate(rng, i, config)
                d = config["withdrawal_budgets"][i % len(config["withdrawal_budgets"])]
                record(seed, family, i, problem, [0, 1, d])
            for i in range(3 if args.smoke else 32):
                scores = [Fraction(rng.randrange(5), 4) for _ in range(4)]
                edges = [(p, c, Fraction(rng.randrange(3), 4))
                         for p, c in itertools.combinations(range(4), 2) if rng.random() < .47]
                problem = make_problem(scores, edges, rng.sample(range(4), rng.randrange(5)),
                                       Fraction(rng.randrange(4), 4))
                record(seed, "exact_grid", i, problem, [0, 1, 2], grid=True)
            print(f"seed={seed} cumulative_cases={total} failures={failed}", flush=True)
    hostile = adversarial(config["seeds"][0])
    elapsed = perf_counter() - started
    report = dict(schema=1, data="synthetic_cpu", cases=total, failed=failed, stats=dict(stats),
                  families=dict(families), adversarial=hostile, config=config, smoke=args.smoke,
                  elapsed_seconds=elapsed, environment=dict(python=sys.version, scipy=scipy.__version__,
                    numpy=np.__version__, os=platform.system(), os_release=platform.release(),
                    machine=platform.machine(), processor=platform.processor(), cpu_count=os.cpu_count()))
    (args.out / "summary.json").write_text(json.dumps(report, default=serialize, indent=2), encoding="utf-8")
    print(json.dumps(report, default=serialize, indent=2), flush=True)
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
