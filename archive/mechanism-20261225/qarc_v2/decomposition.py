"""Weak-component decomposition and allocation of a global withdrawal edit budget."""
from .exact import budget
from .model import ZERO, Solution


def _merge(problem, entries, value, *, lower=None):
    scores = [None] * problem.graph.n
    change, withdrawn, dual = [], [], []
    for vertices, result in entries:
        for original, value_at_node in zip(vertices, result.scores):
            scores[original] = value_at_node
        change.extend(vertices[q] for q in result.changed)
        withdrawn.extend(vertices[q] for q in result.withdrawn)
        dual.extend(((key[0], *(vertices[i] for i in key[1:])), val) for key, val in result.dual)
    return Solution("optimal", value, tuple(scores), tuple(sorted(change)),
                    tuple(sorted(withdrawn)), lower=lower, dual=tuple(dual))


def decompose(problem, solver, *, objective):
    if objective not in {"a", "l0", "l1"}:
        raise ValueError("objective must be a, l0 or l1")
    entries = [(vertices, solver(local)) for vertices, local in problem.split()]
    for state in ("infeasible", "limit", "uncertain", "unsupported"):
        if any(r.status == state for _, r in entries):
            return Solution(state, detail=f"at least one component returned {state}")
    if any(r.status != "optimal" for _, r in entries):
        return Solution("uncertain", detail="component result was not independently exact")
    values = [r.value for _, r in entries]
    value = max(values, default=ZERO) if objective == "a" else sum(values)
    return _merge(problem, entries, value, lower=value)


def decompose_withdrawal(problem, solver, delta=0):
    delta = min(budget(delta), len(problem.query))
    states = {0: (0, [])}
    for vertices, local in problem.split():
        options = [solver(local, d) for d in range(min(delta, len(local.query)) + 1)]
        if any(item.status not in {"optimal", "infeasible"} for item in options):
            return Solution("uncertain", detail="component withdrawal search did not finish")
        next_states = {}
        for used, (cost, entries) in states.items():
            for result in options:
                if result.status != "optimal":
                    continue
                total = used + len(result.changed)
                if total > delta:
                    continue
                new_cost = cost + result.value
                if total not in next_states or new_cost < next_states[total][0]:
                    next_states[total] = (new_cost, entries + [(vertices, result)])
        states = next_states
        if not states:
            return Solution("infeasible", detail="no global budget allocation across components")
    value, entries = min(states.values(), key=lambda state: state[0])
    return _merge(problem, entries, value)
