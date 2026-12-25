"""Independent floating-point LP/MILP models with exact recovery and status handling."""
from dataclasses import replace
from math import isfinite, lcm

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import coo_matrix

from .certificates import primal_ok, verify_l1
from .exact import budget, envelope, repair_result
from .model import ONE, ZERO, Solution, rational


class Rows:
    def __init__(self, variables):
        self.variables = variables
        self.indices = []
        self.columns = []
        self.values = []
        self.rhs = []
        self.keys = []

    def add(self, coefficients, rhs, key=None):
        for column, value in coefficients:
            self.indices.append(len(self.rhs))
            self.columns.append(column)
            self.values.append(float(value))
        self.rhs.append(float(rhs))
        self.keys.append(key)

    def matrix(self):
        return coo_matrix((self.values, (self.indices, self.columns)),
                          shape=(len(self.rhs), self.variables)).tocsc()


def _time_options(seconds):
    if seconds is None:
        return {}
    seconds = float(seconds)
    if not isfinite(seconds) or seconds < 0:
        raise ValueError("time limit must be finite and nonnegative")
    return {"time_limit": seconds}


def _grid(problem):
    return lcm(*(x.denominator for x in (*problem.scores, problem.tau,
                                       *(w for _, _, w in problem.graph.edges))))


def _lp_recover(problem, raw, lower, upper):
    grid = _grid(problem)
    projected = None
    if grid <= 10**10:
        grid_step = ONE / grid
        rounded = tuple(round(rational(x) * grid) * grid_step for x in raw)
        changed = {q for q in problem.query if rounded[q] != problem.scores[q]}
        if primal_ok(problem, rounded, changed, quantity="l1"):
            return rounded
    values = tuple(map(rational, raw))
    for slack in (ZERO, rational("1e-10"), rational("1e-8"), rational("1e-6")):
        bounded_low = [max(lo, val - slack) for lo, val in zip(lower, values)]
        bounded_high = [min(hi, val + slack) for hi, val in zip(upper, values)]
        projected = envelope(problem.graph, bounded_low, bounded_high)
        if projected is not None:
            break
    return projected


def solve_l1(problem, *, time_limit=None):
    options = _time_options(time_limit)
    n, anchors = problem.graph.n, sorted(problem.query)
    lower, upper = problem.bounds(problem.query)
    background = envelope(problem.graph, lower, upper)
    if background is None:
        return Solution("infeasible", detail="exact interval check failed")
    if not anchors:
        return Solution("optimal", ZERO, background, lower=ZERO)
    rows = Rows(n + 2 * len(anchors))
    for a, b, tol in problem.graph.edges:
        if tol < ONE:
            rows.add(((b, 1), (a, -1)), tol, ("edge", a, b))
    for i, q in enumerate(anchors):
        rows.add(((q, 1), (n + 2 * i, -1)), problem.scores[q], ("plus", q))
        rows.add(((q, -1), (n + 2 * i + 1, -1)), -problem.scores[q], ("minus", q))
    objective = [0] * n + [1] * (2 * len(anchors))
    bounds = [(float(lo), float(hi)) for lo, hi in zip(lower, upper)]
    result = linprog(objective, A_ub=rows.matrix(), b_ub=rows.rhs,
                     bounds=bounds + [(0, 1)] * (2 * len(anchors)),
                     method="highs-ds", options=options)
    if result.status == 1:
        return Solution("limit", detail=result.message)
    if not result.success:
        return Solution("uncertain", detail=result.message)
    scores = _lp_recover(problem, result.x[:n], lower, upper)
    if scores is None:
        scores = background
    raw = list(map(float, -result.ineqlin.marginals))
    supports = [
        tuple((key, str(value)) for key, value in zip(rows.keys, raw) if value > 0),
        tuple((key, str(round(value))) for key, value in zip(rows.keys, raw) if round(value) > 0),
    ]
    rank = [(verify_l1(problem, support, scores=scores), support) for support in supports]
    verdict, support = max(rank, key=lambda pair: pair[0].lower)
    recovered = repair_result(problem, scores, objective="l1")
    status = "optimal" if verdict.status == "optimal" else "uncertain"
    return replace(recovered, status=status, lower=verdict.lower, dual=support,
                   detail="" if status == "optimal" else "exact lower and upper bounds differ")


def solve_milp(problem, *, delta=None, time_limit=None):
    """MILP reference. Float backend establishes search status, exact bounds recover scores."""
    withdrawal = delta is not None
    if withdrawal:
        delta = budget(delta)
    options = _time_options(time_limit)
    n = problem.graph.n
    if not n:
        return Solution("reference_optimal", 0, (), detail="empty MILP has exact zero objective")
    denominator = _grid(problem)
    scale = denominator if denominator <= 10**7 else 1
    rows = Rows(3 * n)
    for p, c, tol in problem.graph.edges:
        rows.add(((c, 1), (p, -1)), min(ONE, tol) * scale)
    low = [0] * n
    high = [scale] * n
    binary_edit = [0] * n
    binary_withdraw = [0] * n
    for i, c in enumerate(problem.scores):
        domain_low, domain_high = max(ZERO, c - problem.tau), min(ONE, c + problem.tau)
        if i in problem.query:
            binary_edit[i] = 1
            binary_withdraw[i] = int(withdrawal)
            rows.add(((i, 1), (n + i, -(ONE - c) * scale),
                      (2 * n + i, -(domain_high - c) * scale)), c * scale)
            rows.add(((i, -1), (n + i, -c * scale),
                      (2 * n + i, -(c - domain_low) * scale)), -c * scale)
            rows.add(((n + i, 1), (2 * n + i, 1)), 1)
        elif i in problem.pinned:
            low[i] = high[i] = float(c * scale)
        else:
            low[i], high[i] = float(domain_low * scale), float(domain_high * scale)
    objective = [0] * (3 * n)
    if withdrawal:
        rows.add([(n + q, 1) for q in sorted(problem.query)], delta)
        objective[2 * n:] = binary_withdraw
    else:
        objective[n:2 * n] = binary_edit
    output = milp(objective, integrality=[0] * n + [1] * (2 * n),
                  bounds=Bounds(low + [0] * (2 * n), high + binary_edit + binary_withdraw),
                  constraints=LinearConstraint(rows.matrix(), -np.inf, rows.rhs),
                  options={**options, "mip_rel_gap": 0.0})
    if output.status == 1:
        return Solution("limit", detail=output.message)
    if output.status == 2:
        if envelope(problem.graph, *problem.bounds(problem.query)) is None:
            return Solution("infeasible", detail="exact background check")
        return Solution("reference_infeasible", detail=output.message)
    if not output.success:
        return Solution("uncertain", detail=output.message)
    binaries = output.x[n:]
    if any(abs(v - round(v)) > 1e-6 for v in binaries):
        return Solution("uncertain", detail="backend integrality residual")
    edit = tuple(i for i in range(n) if round(binaries[i]) == 1)
    removed = tuple(i for i in range(n) if round(binaries[n + i]) == 1)
    if set(edit) & set(removed) or (withdrawal and len(edit) > delta):
        return Solution("uncertain", detail="backend edit/withdrawal decisions fail validation")
    scores = envelope(problem.graph, *problem.bounds(edit, removed))
    if scores is None:
        return Solution("uncertain", detail="binary decisions are infeasible in exact arithmetic")
    recovered = repair_result(problem, scores, removed,
                              objective="withdrawal" if withdrawal else "l0")
    if abs(recovered.value - output.fun) > 1e-6:
        return replace(recovered, status="uncertain", detail="exact recovered objective differs")
    return replace(recovered, status="reference_optimal", detail="MILP optimality from backend")
