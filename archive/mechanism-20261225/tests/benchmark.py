"""CPU-only benchmarks. Times include score recovery; graph creation is outside timing."""
import argparse
from dataclasses import asdict
from functools import partial
from fractions import Fraction
import json
from pathlib import Path
import random
from statistics import median
from time import perf_counter_ns

import numpy as np

from qarc_v2.certificates import primal_ok
from qarc_v2.decomposition import decompose
from qarc_v2.exact import envelope, solve_a, solve_l0_enum, withdraw_enum
from qarc_v2.matching import solve_l0_matching, withdraw_matching
from qarc_v2.model import Hierarchy, Problem
from qarc_v2.optimization import solve_milp
from tests.legacy_audit import legacy
from tests.validate import serialize


def cases(seed):
    rng = random.Random(seed)
    for k in [4, 8, 12, 14]:
        n = 20
        scores = tuple(Fraction(i, n - 1) for i in range(n))
        edges = [(i, i + 1, 0) for i in range(n - 1)]
        yield f"ascending_chain_k{k}", Problem(Hierarchy(n, edges), scores, range(k), 1)
    for n, roots, k in [(80, 10, 4), (320, 32, 4), (601, 44, 4), (601, 44, 8)]:
        graph = Hierarchy(n, [(v - roots, v, Fraction(".1")) for v in range(roots, n)])
        scores = [Fraction(rng.randrange(30, 61), 100) for _ in range(n)]
        chosen = rng.sample(range(n * 3 // 4, n), k)
        for idx in chosen:
            scores[idx] = Fraction(".98")
        yield f"sparse_forest_n{n}_k{k}", Problem(graph, scores, chosen, ".15")


def run_case(name, problem, repo, repeats):
    p = problem
    checks = {
        "a_linear": partial(solve_a, p),
        "a_components": partial(decompose, p, solve_a, objective="a"),
        "l0_matching": partial(solve_l0_matching, p),
        "l0_enumeration": partial(solve_l0_enum, p),
        "l0_milp": partial(solve_milp, p),
    }
    if len(p.query) <= 8:
        checks.update({
            "strict_matching": partial(withdraw_matching, p, 0),
            "strict_enumeration": partial(withdraw_enum, p, 0),
            "budget1_matching": partial(withdraw_matching, p, 1),
            "budget1_enumeration": partial(withdraw_enum, p, 1),
        })
    if repo is not None:
        edges = [(a, b) for a, b, _ in p.graph.edges]
        eps = float(p.graph.edges[0][2])
        _, frozen, _ = legacy(repo, edges, p.graph.n, eps)
        score_vector = np.array(list(map(float, p.scores)))
        checks["a_frozen_lp"] = partial(frozen["linf_move"], p.query, score_vector)
        checks["l0_frozen_threshold"] = partial(frozen["l0_le1"], p.query, score_vector,
                                               float(p.tau))
        def legacy_threshold():
            if envelope(p.graph, *p.bounds(legacy=True)) is not None:
                return 0
            for q in sorted(p.query):
                if envelope(p.graph, *p.bounds((q,), legacy=True)) is not None:
                    return 1
            return 2

        checks["l0_legacy_exact_threshold"] = legacy_threshold
    output = {}
    warm = {key: method() for key, method in checks.items()}
    for prefix in ["l0", "strict", "budget1"]:
        if f"{prefix}_enumeration" in warm:
            assert warm[f"{prefix}_enumeration"].value == warm[f"{prefix}_matching"].value
    assert warm["l0_matching"].value == warm["l0_milp"].value
    assert warm["a_linear"].value == warm["a_components"].value
    if repo is not None:
        if warm["a_linear"].value is None:
            assert warm["a_frozen_lp"] is None
        else:
            assert abs(warm["a_frozen_lp"] - float(warm["a_linear"].value)) <= 1e-8
        assert warm["l0_frozen_threshold"] == warm["l0_legacy_exact_threshold"]
    for key, value in warm.items():
        if hasattr(value, "scores") and value.scores is not None:
            quantity = ("a" if key.startswith("a_") else
                        "withdrawal" if key.startswith(("strict", "budget1")) else "l0")
            assert primal_ok(p, value.scores, value.changed, value.withdrawn,
                             quantity=quantity, radius=value.value if quantity == "a" else None)
        output[key] = dict(value=value.value if hasattr(value, "value") else value,
                           status=value.status if hasattr(value, "status") else "legacy_scalar",
                           milliseconds=[])
    rng = random.Random(name)
    for _ in range(repeats):
        order = list(checks)
        rng.shuffle(order)
        for key in order:
            start = perf_counter_ns()
            result = checks[key]()
            elapsed = (perf_counter_ns() - start) / 1_000_000
            assert result == warm[key]
            output[key]["milliseconds"].append(elapsed)
    for stats in output.values():
        stats["median_ms"] = median(stats["milliseconds"])
    return dict(name=name, input=asdict(p), nodes=p.graph.n, edges=len(p.graph.edges),
                query_size=len(p.query), timings=output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("experiment_config.json"))
    parser.add_argument("--repo", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    settings = json.loads(args.config.read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=False)
    results = []
    for name, problem in cases(settings["benchmark_seed"]):
        row = run_case(name, problem, args.repo, settings["benchmark_repeats"])
        results.append(row)
        print(name, {m: round(t["median_ms"], 4) for m, t in row["timings"].items()}, flush=True)
    report = dict(schema=1, data="synthetic_cpu", seed=settings["benchmark_seed"],
                  repeats=settings["benchmark_repeats"], rows=results)
    (args.out / "timings.json").write_text(json.dumps(report, indent=2, default=serialize), encoding="utf-8")
