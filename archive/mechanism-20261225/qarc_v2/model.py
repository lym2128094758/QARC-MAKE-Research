"""Parent → child DAG with nonnegative rational edge tolerances."""
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property
from heapq import heapify, heappop, heappush

ZERO = Fraction(0)
ONE = Fraction(1)


def rational(value):
    if isinstance(value, bool):
        raise ValueError("Boolean is not a numeric input")
    return value if isinstance(value, Fraction) else Fraction(str(value))


@dataclass(frozen=True)
class Hierarchy:
    n: int
    edges: tuple

    def __post_init__(self):
        if type(self.n) is not int or self.n < 0:
            raise ValueError("invalid graph size")
        canonical = {}
        for parent, child, tolerance in self.edges:
            if not all(type(v) is int and 0 <= v < self.n for v in (parent, child)):
                raise ValueError("edge endpoint outside graph")
            tolerance = rational(tolerance)
            if tolerance < 0:
                raise ValueError("edge tolerance must be nonnegative")
            key = (parent, child)
            canonical[key] = min(canonical.get(key, tolerance), tolerance)
        object.__setattr__(self, "edges",
                           tuple((p, c, w) for (p, c), w in sorted(canonical.items())))
        _ = self.order

    @cached_property
    def outgoing(self):
        rows = [[] for _ in range(self.n)]
        for parent, child, tolerance in self.edges:
            rows[parent].append((child, tolerance))
        return tuple(map(tuple, rows))

    @cached_property
    def order(self):
        indegree = [0] * self.n
        for _, child, _ in self.edges:
            indegree[child] += 1
        ready = [v for v, count in enumerate(indegree) if count == 0]
        heapify(ready)
        order = []
        while ready:
            v = heappop(ready)
            order.append(v)
            for child, _ in self.outgoing[v]:
                indegree[child] -= 1
                if indegree[child] == 0:
                    heappush(ready, child)
        if len(order) != self.n:
            raise ValueError("hierarchy must be a DAG")
        return tuple(order)

    def distances(self, source):
        self.nodes((source,))
        distances = {source: ZERO}
        for v in self.order:
            if v in distances:
                for child, tolerance in self.outgoing[v]:
                    candidate = distances[v] + tolerance
                    distances[child] = min(distances.get(child, candidate), candidate)
        return distances

    def nodes(self, nodes):
        nodes = tuple(nodes)
        if any(type(v) is not int or not 0 <= v < self.n for v in nodes):
            raise ValueError("invalid node index")
        if len(set(nodes)) != len(nodes):
            raise ValueError("duplicate node index")
        return frozenset(nodes)

    @cached_property
    def components(self):
        neighbors = [set() for _ in range(self.n)]
        for a, b, _ in self.edges:
            neighbors[a].add(b)
            neighbors[b].add(a)
        seen = set()
        components = []
        for start in range(self.n):
            if start in seen:
                continue
            queue = [start]
            seen.add(start)
            for v in queue:
                for other in neighbors[v] - seen:
                    seen.add(other)
                    queue.append(other)
            components.append(tuple(sorted(queue)))
        return tuple(components)


@dataclass(frozen=True)
class Problem:
    graph: Hierarchy
    scores: tuple
    query: frozenset
    tau: Fraction
    pinned: frozenset = frozenset()

    def __post_init__(self):
        scores = tuple(map(rational, self.scores))
        tau = rational(self.tau)
        query, pinned = self.graph.nodes(self.query), self.graph.nodes(self.pinned)
        if len(scores) != self.graph.n or any(not ZERO <= c <= ONE for c in scores):
            raise ValueError("expected one score in [0,1] per node")
        if query & pinned or tau < ZERO:
            raise ValueError("query and permanent anchors must be disjoint, tau nonnegative")
        object.__setattr__(self, "scores", scores)
        object.__setattr__(self, "tau", tau)
        object.__setattr__(self, "query", query)
        object.__setattr__(self, "pinned", pinned)

    def bounds(self, released=(), withdrawn=(), *, legacy=False, radius=None):
        roles = self.roles(released, withdrawn)
        tau = self.tau if radius is None else rational(radius)
        if tau < 0:
            raise ValueError("radius must be nonnegative")
        lower, upper = [], []
        for v, c in enumerate(self.scores):
            if v in roles.fixed:
                lo, hi = c, c
            elif v in roles.released and not legacy:
                lo, hi = ZERO, ONE
            else:
                lo, hi = max(ZERO, c - tau), min(ONE, c + tau)
            lower.append(lo)
            upper.append(hi)
        return tuple(lower), tuple(upper)

    def roles(self, released=(), withdrawn=()):
        released = self.graph.nodes(released)
        withdrawn = self.graph.nodes(withdrawn)
        if not (released | withdrawn) <= self.query or released & withdrawn:
            raise ValueError("released and withdrawn must be disjoint subsets of query")
        return Roles(self.pinned | (self.query - released - withdrawn), released,
                     frozenset(range(self.graph.n)) - self.pinned - (self.query - withdrawn),
                     withdrawn)

    def split(self):
        components = self.graph.components
        mapping = {v: (index, local) for index, vertices in enumerate(components)
                   for local, v in enumerate(vertices)}
        edges = [[] for _ in components]
        for a, b, w in self.graph.edges:
            component, local_a = mapping[a]
            edges[component].append((local_a, mapping[b][1], w))
        for vertices, local_edges in zip(components, edges):
            n = len(vertices)
            yield vertices, Problem(Hierarchy(n, local_edges), tuple(self.scores[v] for v in vertices),
                                    (i for i, v in enumerate(vertices) if v in self.query),
                                    self.tau, (i for i, v in enumerate(vertices) if v in self.pinned))


@dataclass(frozen=True)
class Roles:
    fixed: frozenset
    released: frozenset
    background: frozenset
    withdrawn: frozenset


@dataclass(frozen=True)
class Solution:
    status: str
    value: Fraction | int | None = None
    scores: tuple | None = None
    changed: tuple = ()
    withdrawn: tuple = ()
    lower: Fraction | None = None
    detail: str = ""
    dual: tuple = ()
