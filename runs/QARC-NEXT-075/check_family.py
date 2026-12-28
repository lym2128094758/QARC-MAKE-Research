"""Rational certificate and direct finite checks for the two-chain construction."""
from fractions import Fraction as Q
from math import comb
from itertools import combinations
from pathlib import Path
import json
if not __debug__:raise RuntimeError("assertions required")
def check(n,r):
    u=Q(2*r,n-1+r)
    p=min(Q(2*r,n),Q(1)) if n>=2*r else Q(0)
    q=min(Q(2*r,n),Q(1))
    def value(w):
        a=Q(r-w,n-2)
        return r*a,(r-1)*a+w/2
    assert min(value(p))==max(value(q))
    assert (min(value(u))==min(value(p)))==(n==2*r)
    assert u==Q(2*comb(n-2,r-1),comb(n-2,r)+2*comb(n-2,r-1))
    if n<=10:
        A=[t for t in combinations(range(n),r) if not {0,1}<=set(t)]
        assert sum(1 for t in A if t[0]<2)==u*len(A)
        for w in [p,q,u]:
            z=[Q(0)]*n
            for t in A:
                weight=Q(w,2*comb(n-2,r-1)) if t[0]<2 else Q(1-w,comb(n-2,r))
                for i in t:z[i]+=weight
            assert all(sum(z[i] for i in t)==value(w)[int(t[0]<2)] for t in A)
    return n==2*r
def inverse():
    # Independent infeasibility test: enumerate Cartesian products of positive witnesses
    # without pruning. A forbidden witness must satisfy all conditions common to them.
    V=set(range(6));pairs=list(combinations(V,2));full=63
    def family(F,b):
        r=F[0].bit_count()
        def profile(m):
            R={i for i in V if m>>i&1}
            for E in combinations(V-R,b):
                cover=R|set(E)
                yield frozenset([('u',i) for i in cover]+[('w',i,j) for i,j in pairs if i in cover or j in cover]+
                  [('s',i,j) for i,j in pairs if i in E or j in E or {i,j}<=R])
        forbidden=[p for m in range(64) if m.bit_count()<=r and m not in F for p in profile(m)]
        states=list(profile(F[0]))
        for m in F[1:]:states=list(set(a&z for z in profile(m) for a in states))
        ok=[a for a in states if not any(a<=z for z in forbidden)]
        return ok
    for F in [[3,5,6,9,18,36],[7,14,21,35]]:
        for G in [F,[m^full for m in F]]:
            for b in range(7-G[0].bit_count()):
                ok=family(G,b)
                if len(F)==4 and b==0:
                    assert len(ok)==1 and len(ok[0])==6 and all(x[0]=='w' for x in ok[0])
                    # No proper subset of this graph has the required cover family.
                    for omitted in ok[0]:
                        e=ok[0]-{omitted}
                        assert any(m not in G and m.bit_count()<=3 and all(m>>i&1 or m>>j&1 for _,i,j in e) for m in range(64))
                else:assert not ok
if __name__=='__main__':
    pairs=[check(n,r) for n in range(5,129) for r in range(2,n-1)]
    print('PASS closed form',len(pairs),'uniform_optimal',sum(pairs))
    inverse();print('PASS inverse decision including active-label triples and complement')
