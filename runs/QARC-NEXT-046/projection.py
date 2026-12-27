"""Projected antichains for M5. Pure stdlib. Exact integer or Fraction input.
Public API solve(q,gaps,tau,budget) -> Family; gaps MUST include every positive
transitive path excess, at shortest tolerance, including nonquery endpoints.
The family does not count release supports or continuous feasible witnesses.
"""
from itertools import combinations
from math import comb, prod


def shortest(n, edges):
    """Return dict of reachable ordered pairs to shortest tolerance (DAG)."""
    from graphlib import TopologicalSorter
    idx = {i: [] for i in range(n)}
    children = {i: [] for i in range(n)}
    for a,b,w in edges:
        if w < 0 or a not in idx or b not in idx:
            raise ValueError('nonnegative edge tolerances and valid vertices required')
        idx[b].append(a)
        children[a].append((b,w))
    order = list(TopologicalSorter(idx).static_order())
    paths = [{} for _ in order]
    for a in reversed(order):
        for b,w in children[a]:
            paths[a][b] = min(paths[a].get(b,w),w)
            for c,t in paths[b].items():
                paths[a][c] = min(paths[a].get(c,w+t),w+t)
    return {(a,b):w for a,row in enumerate(paths) for b,w in row.items()}


def positive(score,dist):
    return [(a,b,d) for (a,b),w in dist.items() if (d:=score[b]-score[a]-w)>0]


class Family:
    def __init__(self,q,gaps,tau,budget):
        q = tuple(q)
        if len(set(q)) != len(q) or tau < 0 or type(budget) is not int or budget<0:
            raise ValueError('invalid query, radius or budget')
        self.Q = Q = frozenset(q)
        self.b = min(len(q),budget)
        self.out = {u:set() for u in q}
        self.near = {u:set() for u in q}
        severe,hard = [],[]
        for i,j,x in gaps:
            if i==j:
                raise ValueError('irreflexive relation required')
            if x<=0:
                continue
            if i in Q and j in Q:
                self.out[i].add(j)
                self.near[i].add(j)
                self.near[j].add(i)
            if x>tau:
                severe.append((i,j))
            if x>tau+tau:
                hard.append((i,j))
        # Maximum attainable fixed count under a full edit allowance.
        self.layers = []
        self._cache = {}
        self.r = None
        for free in combinations(q,self.b):
            E = frozenset(free)
            if any(i not in E and j not in E for i,j in hard):
                continue
            bad = {v for i,j in severe if i not in E and j not in E for v in (i,j)}
            A = Q-E-bad
            w = self.width(A)
            r = len(q)-self.b-w
            if self.r is None or r<self.r:
                self.r = r
                self.layers = []
            if r==self.r:
                self.layers.append((E,A))
        self.upper = None if self.r is None else min(comb(len(Q), self.r),
            sum(self._matching(A)[1] for _,A in self.layers))

    def _matching(self,A):
        # Unit bipartite matching and chain product for a counting bound.
        A = frozenset(A)
        if A not in self._cache:
            mate = {}
            def augment(i,seen):
                for j in self.out[i]:
                    if j not in A or j in seen:
                        continue
                    seen.add(j)
                    if j not in mate or augment(mate[j],seen):
                        mate[j] = i
                        return True
                return False
            for i in sorted(A):
                augment(i,set())
            nxt = {u:v for v,u in mate.items()}
            lens = []
            for i in A-mate.keys():
                h = 1
                while i in nxt:
                    h += 1
                    i = nxt[i]
                lens.append(h)
            if sum(lens)!=len(A):raise ValueError('not a partial order')
            self._cache[A] = (len(A)-len(mate),prod(lens))
        return self._cache[A]

    def width(self,A):
        return self._matching(A)[0]

    def antichain(self,T):
        return not any(self.out[v] & T for v in T)

    def allowed(self,T):
        return self.Q-T-set().union(*(self.near[v] for v in T))

    def exists(self,withdraw=(),retain=()):
        """Does some original optimum withdraw and retain these vertices?"""
        W,L = frozenset(withdraw),frozenset(retain)
        if W & L or not (W|L)<=self.Q:
            raise ValueError('invalid conditioning')
        for E,A in self.layers:
            T = L-E
            if W & E or not T<=A or not self.antichain(T):
                continue
            if len(T)+self.width((A-W)&self.allowed(T))==self.width(A):
                return True
        return False

    def backbone(self):
        if self.r is None:
            return None
        M = frozenset(v for v in self.Q if not self.exists(retain=[v]))
        P = frozenset(v for v in self.Q if self.exists(withdraw=[v]))
        return dict(M=M,P=P,K=self.Q-P,U=P-M)

    def swap(self,i,j):
        """Can an optimal withdrawal exchange i for j with all other actions fixed?"""
        if i==j or not {i,j}<=self.Q:
            raise ValueError('distinct query vertices required')
        if not self.r:
            return False
        for E,A in self.layers:
            if i in E:continue
            B = self.Q-E-{i}
            for D,H in self.layers:
                if j in D:continue
                C = self.Q-D-{j}
                Y,Z = B-C,C-B
                if not Y<=A or not Z<=H or not self.antichain(Y) or not self.antichain(Z):
                    continue
                size = len(B&C)-self.r+1
                if 0<=size<=self.width(B&C&A&H&self.allowed(Y)&self.allowed(Z)):
                    return True
        return False

    def enumerate_small(self,max_trials=65536):
        """Enumerate only when number of distinct proposed withdrawals fits the cap."""
        if self.r is None:
            return set()
        if comb(len(self.Q),self.r)>max_trials:
            raise OverflowError('use membership queries instead')
        return {frozenset(W) for W in combinations(self.Q,self.r) if self.exists(W)}


def solve(q,gaps,tau,budget):
    return Family(q,gaps,tau,budget)
