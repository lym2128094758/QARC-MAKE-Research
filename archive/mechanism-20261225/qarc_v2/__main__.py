"""Run a QARC operation on a self-contained JSON instance."""
import argparse
from dataclasses import asdict
from fractions import Fraction
import json
from pathlib import Path

from .certificates import verify_l0, verify_l1
from .exact import path_conflict, solve_a, solve_antichain, solve_l0_enum, withdraw_enum
from .matching import solve_l0_matching, withdraw_matching
from .model import Hierarchy, Problem
from .optimization import solve_l1, solve_milp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("instance", type=Path)
    parser.add_argument("--method", default="l0-enum",
                        choices=["a", "paths", "l0-enum", "l0-matching", "l1",
                                 "antichain-l0", "antichain-l1", "milp",
                                 "withdraw-enum", "withdraw-matching", "withdraw-milp"])
    parser.add_argument("--delta", type=int, default=0)
    parser.add_argument("--l1-threshold")
    parser.add_argument("--time-limit", type=float)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    try:
        data = json.loads(args.instance.read_text(encoding="utf-8-sig"), parse_float=str)
        p = Problem(Hierarchy(len(data["scores"]), data["edges"]), data["scores"],
                    data["query"], data["tau"], data.get("pinned", ()))
        method = args.method
        if method == "paths":
            conflict, witness = path_conflict(p)
            out = dict(conflict=conflict, conflict_pair=witness,
                       distances={v: p.graph.distances(v) for v in range(p.graph.n)})
        else:
            solvers = {
                "a": lambda: solve_a(p), "l0-enum": lambda: solve_l0_enum(p),
                "l0-matching": lambda: solve_l0_matching(p),
                "l1": lambda: solve_l1(p, time_limit=args.time_limit),
                "antichain-l0": lambda: solve_antichain(p, objective="l0"),
                "antichain-l1": lambda: solve_antichain(p),
                "milp": lambda: solve_milp(p, time_limit=args.time_limit),
                "withdraw-enum": lambda: withdraw_enum(p, args.delta),
                "withdraw-matching": lambda: withdraw_matching(p, args.delta),
                "withdraw-milp": lambda: solve_milp(p, delta=args.delta, time_limit=args.time_limit),
            }
            result = solvers[method]()
            out = asdict(result)
            if args.verify and method in {"l0-enum", "l0-matching", "antichain-l0",
                                          "withdraw-enum", "withdraw-matching"}:
                d = args.delta if method.startswith("withdraw-") else None
                out["independent_check"] = verify_l0(p, result, delta=d)
            if method == "l1" and (args.verify or args.l1_threshold is not None) and result.scores is not None:
                out["independent_check"] = asdict(verify_l1(p, result.dual, scores=result.scores,
                                                              delta=args.l1_threshold))
    except (KeyError, TypeError, ValueError, OSError, ZeroDivisionError) as exc:
        parser.error(str(exc))
    print(json.dumps(out, indent=2, default=_fraction_json))


def _fraction_json(value):
    if isinstance(value, Fraction):
        return str(value)
    raise TypeError(type(value))


if __name__ == "__main__":
    main()
