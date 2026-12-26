"""Verify persisted real-data witnesses and projection threshold decisions."""
import argparse
from collections import Counter
from pathlib import Path
import time

import numpy as np

from diagnose import SCALE, EPS, TAUS, Scores, dump, load
from summarize import checked_rows


def verified_witness(state, q, tau, result, *, withdrawal=False):
    original = state.s
    zq = result["displayed"]
    removed = result.get("removed", [])
    retained = sorted(set(q) - set(removed))
    if len(retained) != len(zq) or (removed and not withdrawal) or not set(removed) <= set(q):
        raise ValueError("malformed saved query assignments")
    lo = np.maximum(0, original - tau)
    hi = np.minimum(SCALE, original + tau)
    lo[retained] = hi[retained] = zq
    if np.any(lo > hi) or np.any(lo < 0) or np.any(hi > SCALE):
        raise ValueError("invalid saved score box")
    z = state.g.witness(lo, hi)
    if z is None or np.any(z[state.g.ec] - z[state.g.ep] > EPS):
        raise ValueError("saved query scores fail independent raw-edge extension")
    edits = [v for v, x in zip(retained, zq) if x != original[v]]
    if edits != result["edits"] or sum(abs(x-int(original[v])) for v, x in zip(retained, zq)) != result["disp"]:
        raise ValueError("saved edit set or displacement is wrong")


def certified_projection(state, q, tau, result):
    q = sorted(q)
    lo, hi = np.maximum(0, state.s - tau), np.minimum(SCALE, state.s + tau)
    lo[q], hi[q] = 0, SCALE
    tightened = state.g.witness(lo, hi)
    if result["status"] == "infeasible":
        if tightened is not None or result["decision"] != ["infeasible", "infeasible"]:
            raise ValueError("false infeasibility")
        return
    if "displayed" not in result:
        if result["decision"] != ["uncertain", "uncertain"]:
            raise ValueError("uncertified projection decision")
        return
    verified_witness(state, q, tau, result)
    least = lo.copy()
    for a, b in reversed(state.g.layers):
        np.maximum.at(least, a, least[b] - EPS)
    res_z, res_u = dict.fromkeys(q, 0), dict.fromkeys(q, 1)
    dual, guard = 0, set()
    for op, *key, mu in result["dual"]:
        signature = (op, *key)
        if signature in guard or type(mu) is not int or mu < 0 or not set(key) <= set(q):
            raise ValueError("malformed projection certificate")
        guard.add(signature)
        if op == "path":
            a, b = key
            dual -= mu * state.g.dist[a, b]
            res_z[a] -= mu
            res_z[b] += mu
        else:
            (v,) = key
            sign = {"plus": 1, "signed_minus": -1}[op]
            dual -= sign * mu * int(state.s[v])
            res_z[v] += sign * mu
            res_u[v] -= mu
    for v in q:
        dual += res_z[v]*int(least[v] if res_z[v] >= 0 else tightened[v])
        dual += min(0, res_u[v]) * SCALE
    lower, upper = max(0, int(dual)), result["disp"]
    decisions = ["within" if upper <= d else "over" if lower > d else "uncertain"
                 for d in (15*SCALE//100, 30*SCALE//100)]
    if (lower != result["lower"] or upper != result["upper"] or lower > upper
            or result["decision"] != decisions or (lower == upper) != (result["status"] == "optimal")):
        raise ValueError("saved L1 interval, optimality or threshold status failed re-verification")


def run(args):
    start = time.perf_counter()
    graph, ids, data, _, _ = load(args.data)
    counts, failures = Counter(), []
    for r in checked_rows(args.repairs):
        state = Scores(graph, data[r["model"]][r["i"]])
        q, tau = r["q"], TAUS[r["t"]]
        try:
            if ids[r["i"]] != r["id"]:
                raise ValueError("wrong row key")
            certified_projection(state, q, tau, r["projection"])
            counts["projection"] += 1
            for method in ("greedy", "confidence"):
                result = r[method]
                if result["status"] == "feasible":
                    verified_witness(state, q, tau, result)
                counts[method] += 1
            if r["withdrawal"] is not None:
                for delta, branch in r["withdrawal"].items():
                    candidates = [branch[m] for m in ("exact", "lowest", "violation")] + branch["random"]
                    for result in candidates:
                        if result["status"] == "feasible":
                            verified_witness(state, q, tau, result, withdrawal=True)
                            if len(result["edits"]) > int(delta):
                                raise ValueError("M5 retained edit budget exceeded")
                        counts[f"withdrawal_delta{delta}"] += 1
        except (ArithmeticError, ValueError, KeyError) as exc:
            failures.append(dict(id=r["id"], model=r["model"], budget=r["t"], error=str(exc)))
    dump(args.out, dict(counts=counts, failures=failures, elapsed_seconds=time.perf_counter()-start))
    print(f"Rechecked {dict(counts)} with {len(failures)} failures", flush=True)
    if failures:
        raise ArithmeticError("saved witness or certificate audit failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("data", "repairs", "out"):
        p.add_argument(f"--{name}", type=Path, required=True)
    run(p.parse_args())
