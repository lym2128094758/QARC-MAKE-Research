"""Independent certificate verification from scores, roles and raw graph edges."""
from dataclasses import dataclass
from itertools import combinations

from .model import ONE, ZERO, rational


def primal_ok(problem, scores, changed=(), withdrawn=(), *, quantity="l0", radius=None):
    """Validate score, queried-set, background, permanent-anchor and edge constraints."""
    if scores is None or quantity not in {"a", "l0", "l1", "withdrawal"}:
        return False
    try:
        z = tuple(map(rational, scores))
        changed = problem.graph.nodes(changed)
        withdrawn = problem.graph.nodes(withdrawn)
        allowance = problem.tau if radius is None else rational(radius)
    except (ValueError, TypeError, ZeroDivisionError, OverflowError):
        return False
    if not (withdrawn | changed) <= problem.query or withdrawn & changed:
        return False
    if (quantity != "withdrawal" and withdrawn) or (quantity == "a" and changed):
        return False
    if len(z) != problem.graph.n or any(x < ZERO or x > ONE for x in z):
        return False
    if changed != {q for q in problem.query - withdrawn if z[q] != problem.scores[q]}:
        return False
    if allowance < ZERO:
        return False
    for v, c in enumerate(problem.scores):
        if v in problem.pinned and z[v] != c:
            return False
        if (v in withdrawn or v not in problem.query | problem.pinned) and abs(z[v] - c) > allowance:
            return False
    return all(z[child] - z[parent] <= tolerance
               for parent, child, tolerance in problem.graph.edges)


def independent_feasible(problem, edit, withdraw):
    """Least-score relaxation using raw edges and independently rebuilt intervals."""
    lower, upper = [], []
    for v, c in enumerate(problem.scores):
        if v in edit:
            lo, hi = ZERO, ONE
        elif v in problem.pinned or (v in problem.query and v not in withdraw):
            lo, hi = c, c
        else:
            lo = max(ZERO, c - problem.tau)
            hi = min(ONE, c + problem.tau)
        lower.append(lo)
        upper.append(hi)
    for _ in range(len(lower)):
        moved = False
        for p, c, tolerance in reversed(problem.graph.edges):
            minimum_parent = lower[c] - tolerance
            if minimum_parent > lower[p]:
                lower[p] = minimum_parent
                moved = True
                if minimum_parent > upper[p]:
                    return False
        if not moved:
            return True
    return True


def verify_l0(problem, solution, *, delta=None):
    """Check optimality or infeasibility by independent, exhaustive refutation."""
    if delta is not None and (type(delta) is not int or delta < 0):
        raise ValueError("invalid edit budget")
    q = tuple(sorted(problem.query))
    if solution.status == "optimal":
        if not primal_ok(problem, solution.scores, solution.changed, solution.withdrawn,
                         quantity="l0" if delta is None else "withdrawal"):
            return False
        target = len(solution.changed) if delta is None else len(solution.withdrawn)
        if type(solution.value) is not int or target != solution.value:
            return False
        if delta is not None and len(solution.changed) > delta:
            return False
    elif solution.status == "infeasible":
        if solution.scores is not None or solution.value is not None or solution.changed or solution.withdrawn:
            return False
        if delta is None:
            return not independent_feasible(problem, set(q), set())
        target = len(q) + 1
    else:
        return False
    for size in range(target):
        for subset in combinations(q, size):
            action = set(subset)
            if delta is None:
                if independent_feasible(problem, action, set()):
                    return False
                continue
            retained = sorted(problem.query - action)
            for edits in range(min(delta, len(retained)) + 1):
                if any(independent_feasible(problem, set(edit), action)
                       for edit in combinations(retained, edits)):
                    return False
    return True


@dataclass(frozen=True)
class L1Check:
    status: str
    lower: object = None
    upper: object = None
    decision: str = "uncertain"
    residual: object = None


def verify_l1(problem, multipliers, *, scores=None, delta=None):
    """Apply exact bounded-residual weak duality without trusting a solver matrix.

    Keys are ('edge', p, c), ('plus', q), ('minus', q). Missing entries are zero.
    Node/auxiliary domains are intrinsic bounds, not supplied by the certificate.
    """
    rows = {(p, c): w for p, c, w in problem.graph.edges}
    guard = set()
    rz = [ZERO] * problem.graph.n
    rplus = dict.fromkeys(problem.query, ONE)
    rminus = dict.fromkeys(problem.query, ONE)
    bound = ZERO
    try:
        threshold = None if delta is None else rational(delta)
        if threshold is not None and threshold < 0:
            return L1Check("invalid")
        for key, scalar in multipliers:
            lam = rational(scalar)
            if not isinstance(key, (tuple, list)):
                return L1Check("invalid")
            key = tuple(key)
            if lam < 0 or key in guard:
                return L1Check("invalid")
            guard.add(key)
            match key:
                case ("edge", a, b) if type(a) is int and type(b) is int and (a, b) in rows:
                    rz[a] -= lam
                    rz[b] += lam
                    bound -= lam * rows[a, b]
                case ("plus", q) if type(q) is int and q in problem.query:
                    rz[q] += lam
                    rplus[q] -= lam
                    bound -= lam * problem.scores[q]
                case ("minus", q) if type(q) is int and q in problem.query:
                    rz[q] -= lam
                    rminus[q] -= lam
                    bound += lam * problem.scores[q]
                case _:
                    return L1Check("invalid")
        for v, c in enumerate(problem.scores):
            lo, hi = ZERO, ONE
            if v in problem.pinned:
                lo = hi = c
            elif v not in problem.query:
                lo, hi = max(ZERO, c - problem.tau), min(ONE, c + problem.tau)
            bound += min(rz[v] * lo, rz[v] * hi)
        remaining = [*rplus.values(), *rminus.values()]
        bound += sum((min(ZERO, x) for x in remaining), ZERO)
        bound = max(ZERO, bound)  # The original objective is nonnegative.
        upper = None
        if scores is not None:
            scores = tuple(map(rational, scores))
            if len(scores) != problem.graph.n:
                return L1Check("invalid")
            changed = {q for q in problem.query if scores[q] != problem.scores[q]}
            if not primal_ok(problem, scores, changed, quantity="l1"):
                return L1Check("invalid")
            upper = sum((abs(scores[q] - problem.scores[q]) for q in problem.query), ZERO)
        if upper is not None and bound > upper:
            raise ArithmeticError("verified dual lower bound exceeds feasible primal")
    except (ValueError, TypeError, ZeroDivisionError, OverflowError):
        return L1Check("invalid")
    decision = "uncertain"
    if threshold is not None:
        if bound > threshold:
            decision = "over_budget"
        elif upper is not None and upper <= threshold:
            decision = "within_budget"
    residual = max(map(abs, [*rz, *remaining]), default=ZERO)
    return L1Check("optimal" if upper == bound else "valid_bound", bound, upper, decision, residual)
