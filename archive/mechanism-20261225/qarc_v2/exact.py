"""Exact interval propagation, A, E-L0 and antichain solvers."""
from itertools import combinations

from .model import ONE, ZERO, Solution


def subsets(nodes, limit=None):
    nodes = sorted(nodes)
    for size in range(len(nodes) + 1 if limit is None else min(limit, len(nodes)) + 1):
        yield from combinations(nodes, size)


def budget(delta):
    if type(delta) is not int or delta < 0:
        raise ValueError("edit budget must be a nonnegative integer")
    return delta


def envelope(graph, lower, upper, *, both=False):
    """Return the maximal extension, or both lower and upper attainable envelopes."""
    high = list(upper)
    for p in graph.order:
        for c, tolerance in graph.outgoing[p]:
            high[c] = min(high[c], high[p] + tolerance)
    if any(hi < lo for lo, hi in zip(lower, high)):
        return None
    if not both:
        return tuple(high)
    low = list(lower)
    for p in reversed(graph.order):
        for c, tolerance in graph.outgoing[p]:
            low[p] = max(low[p], low[c] - tolerance)
    return tuple(low), tuple(high)


def path_conflict(problem, nodes=None):
    nodes = problem.query | problem.pinned if nodes is None else problem.graph.nodes(nodes)
    worst = ZERO
    witness = None
    for a in sorted(nodes):
        for b, d in problem.graph.distances(a).items():
            if b in nodes and (conflict := problem.scores[b] - problem.scores[a] - d) > worst:
                worst, witness = conflict, (a, b, d)
    return worst, witness


def solve_a(problem):
    """For each endpoint keep minimum ancestral C + distance by anchor status."""
    fixed = problem.query | problem.pinned
    frontier = [[None] * problem.graph.n for _ in range(2)]
    for v, score in enumerate(problem.scores):
        frontier[int(v not in fixed)][v] = score
    radius = ZERO
    for p in problem.graph.order:
        for ancestor_free, source in enumerate(frontier):
            if source[p] is None:
                continue
            gap = problem.scores[p] - source[p]
            moving_endpoints = ancestor_free + int(p not in fixed)
            if gap > 0:
                if moving_endpoints == 0:
                    return Solution("infeasible", detail="fixed anchors conflict")
                radius = max(radius, gap / moving_endpoints)
            for c, tolerance in problem.graph.outgoing[p]:
                candidate = source[p] + tolerance
                if source[c] is None or candidate < source[c]:
                    source[c] = candidate
    scores = envelope(problem.graph, *problem.bounds(radius=radius))
    if scores is None:
        raise ArithmeticError("A radius disagrees with exact interval feasibility")
    return Solution("optimal", radius, scores, lower=radius)


def repair_result(problem, scores, withdrawn=(), *, objective="l0"):
    withdrawn = tuple(sorted(withdrawn))
    changed = tuple(v for v in sorted(problem.query - set(withdrawn))
                    if scores[v] != problem.scores[v])
    if objective == "l0":
        value = len(changed)
    elif objective == "l1":
        value = sum((abs(scores[v] - problem.scores[v]) for v in changed), ZERO)
    else:
        value = len(withdrawn)
    return Solution("optimal", value, scores, changed, withdrawn)


def solve_l0_enum(problem, *, legacy=False):
    if envelope(problem.graph, *problem.bounds(problem.query, legacy=legacy)) is None:
        return Solution("infeasible", detail="background or permanent anchors conflict")
    for released in subsets(problem.query):
        scores = envelope(problem.graph, *problem.bounds(released, legacy=legacy))
        if scores is not None:
            return repair_result(problem, scores)
    raise ArithmeticError("fully released instance was feasible")


def withdraw_enum(problem, delta=0):
    delta = budget(delta)
    for withdrawn in subsets(problem.query):
        for released in subsets(problem.query - set(withdrawn), delta):
            scores = envelope(problem.graph, *problem.bounds(released, withdrawn))
            if scores is not None:
                return repair_result(problem, scores, withdrawn, objective="withdrawal")
    return Solution("infeasible", detail="no withdrawal subset fits the edit budget")


def solve_antichain(problem, *, objective="l1"):
    if objective not in ("l0", "l1"):
        raise ValueError("expected l0 or l1")
    for q in problem.query:
        if any(r != q and r in problem.query for r in problem.graph.distances(q)):
            return Solution("unsupported", detail="query is not an antichain")
    lower, upper = problem.bounds(problem.query)
    bounds = envelope(problem.graph, lower, upper, both=True)
    if bounds is None:
        return Solution("infeasible", detail="background or permanent anchors conflict")
    minima, maxima = bounds
    lower, upper = list(lower), list(upper)
    for q in problem.query:
        lower[q] = upper[q] = min(maxima[q], max(minima[q], problem.scores[q]))
    scores = envelope(problem.graph, lower, upper)
    if scores is None:
        raise ArithmeticError("antichain projection failed to extend")
    return repair_result(problem, scores, objective=objective)
