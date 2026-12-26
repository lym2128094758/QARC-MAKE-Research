"""Check the archived exact solver contract on a small real-score smoke subset."""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import sys

import numpy as np


RUNS = Path(__file__).resolve().parents[1]
ROOT = RUNS.parent
sys.path.insert(0, str(ROOT / "archive/mechanism-20261225"))
sys.path.insert(0, str(RUNS / "QARC-NEXT-001"))
from asset_preflight import hierarchy
from qarc_v2.certificates import primal_ok, verify_l0, verify_l1
from qarc_v2.exact import solve_a, solve_l0_enum
from qarc_v2.matching import solve_l0_matching
from qarc_v2.model import Hierarchy, Problem
from qarc_v2.optimization import solve_l1


def run(root, score_paths):
    records = []
    order = None
    for path in score_paths:
        receipt = json.loads((path.parent / "summary.json").read_bytes())
        if receipt["mode"] != "smoke":
            raise ValueError("integration only accepts a real 16-image smoke artifact")
        with np.load(path, allow_pickle=False) as file:
            mids, ids, scores = list(file["mids"]), list(file["ids"]), file["scores"]
        if scores.shape != (16, 601):
            raise ValueError("unexpected smoke score shape")
        if order is not None and order != (ids, mids):
            raise ValueError("two smoke score axes differ")
        order = ids, mids
        idx = {mid: i for i, mid in enumerate(mids)}
        edges, _ = hierarchy(root / "papers/bbox_labels_600_hierarchy.json", set(mids))
        graph = Hierarchy(len(mids), [(idx[p], idx[c], ".10") for p, c in edges])
        for i in (0, 5, 10, 15):
            q = sorted(range(len(mids)), key=lambda j: (-float(scores[i, j]), mids[j]))[:4]
            problem = Problem(graph, tuple(map(float, scores[i])), q, ".20")
            a = solve_a(problem)
            if a.status == "optimal" and not primal_ok(problem, a.scores, quantity="a", radius=a.value):
                raise ArithmeticError("invalid A-layer witness")
            l0, match = solve_l0_enum(problem), solve_l0_matching(problem)
            if (l0.status, l0.value) != (match.status, match.value) or not verify_l0(problem, match):
                raise ArithmeticError("L0 comparison or witness failed")
            if (a.status == "optimal" and a.value <= problem.tau) != (l0.status == "optimal" and l0.value == 0):
                raise ArithmeticError("A budget feasibility disagrees with zero-edit L0")
            l1 = solve_l1(problem)
            cert = None
            if l0.status == "infeasible":
                if l1.status != "infeasible" or l1.scores is not None:
                    raise ArithmeticError("L0 and L1 feasibility disagree")
            else:
                if l1.status not in {"optimal", "uncertain"} or l1.scores is None:
                    raise ArithmeticError("L1 did not return a feasible witness")
                verdict = verify_l1(problem, l1.dual, scores=l1.scores)
                if verdict.status == "invalid" or verdict.upper != l1.value:
                    raise ArithmeticError("L1 witness verification failed")
                cert = dict(status=verdict.status, lower=verdict.lower, upper=verdict.upper)
            records.append(dict(model=receipt["backbone"], row=i, ImageID=ids[i], query_mids=[mids[j] for j in q],
                                a_status=a.status, a_value=a.value, l0_status=l0.status,
                                l0_value=l0.value, l0_witness_verified=True, l1_status=l1.status,
                                l1_certificate=cert))
    return dict(scope="individual solver-interface checks on fixed smoke rows",
                epsilon=".10", tau=".20", k=4, checks=records)


def encode(value):
    if isinstance(value, Fraction):
        return str(value)
    raise TypeError(type(value).__name__)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--scores", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.root, args.scores)
    with args.out.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2, default=encode)
        stream.write("\n")
    print(f"Verified solver interfaces on {len(result['checks'])} model-image inputs")
