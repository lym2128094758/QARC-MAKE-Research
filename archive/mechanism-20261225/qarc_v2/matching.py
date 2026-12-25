"""Candidate solvers for pure DAG difference constraints, with primal recovery."""
from collections import deque

from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from .exact import budget, envelope, repair_result, subsets
from .model import Solution


def _largest_antichain(graph, nodes, conflict=None):
    nodes = tuple(sorted(nodes))
    if not nodes:
        return set()
    index = {v: i for i, v in enumerate(nodes)}
    adjacency = [[] for _ in nodes]
    for i, a in enumerate(nodes):
        for b, distance in graph.distances(a).items():
            if a != b and b in index and (conflict is None or conflict(a, b, distance)):
                adjacency[i].append(index[b])
    left_indices = [i for i, row in enumerate(adjacency) for _ in row]
    right_indices = [j for row in adjacency for j in row]
    graph = csr_matrix(([1] * len(left_indices), (left_indices, right_indices)),
                       shape=(len(nodes), len(nodes)))
    left_match = maximum_bipartite_matching(graph, perm_type="column")
    right_match = {j: i for i, j in enumerate(left_match) if j >= 0}

    # Alternating reachability from unmatched left vertices gives a minimum cover.
    left_seen = {i for i, j in enumerate(left_match) if j < 0}
    right_seen = set()
    queue = deque(sorted(left_seen))
    while queue:
        left = queue.popleft()
        for right in adjacency[left]:
            if right == left_match[left] or right in right_seen:
                continue
            right_seen.add(right)
            if right in right_match and right_match[right] not in left_seen:
                left_seen.add(right_match[right])
                queue.append(right_match[right])
    result = {v for i, v in enumerate(nodes) if i in left_seen and i not in right_seen}
    if len(result) != len(nodes) - len(right_match):
        raise ArithmeticError("recovered antichain has incorrect cardinality")
    return result


def _fixed_candidates(problem, released, withdrawal):
    candidates = problem.query - set(released)
    if withdrawal:
        # Every nonreleased candidate starts in its background box, including
        # the candidates that will ultimately be fixed rather than withdrawn.
        intervals = problem.bounds(released, candidates)
    else:
        intervals = problem.bounds(problem.query)
        candidates = problem.query
    limits = envelope(problem.graph, *intervals, both=True)
    if limits is None:
        return None
    low, high = limits
    eligible = {q for q in candidates if low[q] <= problem.scores[q] <= high[q]}
    return _largest_antichain(problem.graph, eligible,
                              lambda a, b, d: problem.scores[b] - problem.scores[a] > d)


def select_antichain(graph, k, *, candidates=None):
    """Return a deterministic size-k antichain, or None when there is none."""
    k = budget(k)
    if k == 0:
        return ()
    nodes = range(graph.n) if candidates is None else graph.nodes(candidates)
    if k > len(nodes):
        return None
    result = sorted(_largest_antichain(graph, nodes))
    return tuple(result[:k]) if len(result) >= k else None


def solve_l0_matching(problem):
    fixed = _fixed_candidates(problem, (), False)
    if fixed is None:
        return Solution("infeasible", detail="background or permanent anchors conflict")
    scores = envelope(problem.graph, *problem.bounds(problem.query - fixed))
    if scores is None:
        raise ArithmeticError("matching selected an infeasible fixed set")
    return repair_result(problem, scores)


def withdraw_matching(problem, delta=0):
    delta = budget(delta)
    best = Solution("infeasible", detail="no withdrawal subset fits the edit budget")
    for released in subsets(problem.query, delta):
        fixed = _fixed_candidates(problem, released, True)
        if fixed is None:
            continue
        withdrawn = problem.query - fixed - set(released)
        if best.value is not None and len(withdrawn) >= best.value:
            continue
        scores = envelope(problem.graph, *problem.bounds(released, withdrawn))
        if scores is None:
            raise ArithmeticError("matching selected an infeasible withdrawal")
        best = repair_result(problem, scores, withdrawn, objective="withdrawal")
        if best.value == 0:
            break
    return best
