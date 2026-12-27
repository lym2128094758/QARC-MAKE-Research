"""Exact logical checks of boundary examples. Not empirical data."""
from fractions import Fraction as F
from itertools import combinations
def feasible(values,edges,tau,hold=(),free=(),cap=None):
    # Units of 1/100. Independent repeated edge relaxation with arbitrary weights.
    lower=[]; upper=[]
    for j,x in enumerate(values):
        r=(0 if j in hold else (100 if cap is None else cap) if j in free else tau)
        lower.append(max(0,x-r)); upper.append(min(100,x+r))
    for _ in values:
        for i,j,d in edges:
            upper[j]=min(upper[j],upper[i]+d)
    return all(x<=y for x,y in zip(lower,upper))
def d(values,edges,tau,q,cap=None):
    return all(feasible(values,edges,tau,free=[x],cap=cap) for x in set(q))
def w(values,edges,tau,q,budget,empty=True):
    for n in range(len(q)+int(empty)):
        for drop in combinations(q,n):
            kept=set(q)-set(drop)
            for k in range(min(len(kept),budget)+1):
                for edit in combinations(kept,k):
                    if feasible(values,edges,tau,kept-set(edit),edit):
                        return n
    return None
def run():
    single=[(0,1,0)]
    assert d([0,100,0],single,0,[0])
    assert d([0,100,0],single,0,[0,1,1])
    assert not d([0,100,0],single,0,[0,1,2])
    assert w([0,100],single,0,[0,1],0) is None
    assert d([0,40,0],single,20,[0,1,2])
    assert d([0,40,0],single,20,[0,1,2],20)
    assert not d([0,40,0],single,20,[0,1,2],10)
    assert not feasible([0,35,70],[(0,1,10),(1,2,10)],20,free=[1])
    assert not feasible([0,30,30,60],[(0,1,5),(1,3,5),(0,2,25),(2,3,25)],20)
    assert not d([0,0,0],[(0,1,-10)],5,[0,1,2])
    assert not d([0,100,0,0,0],single,20,[2,3,4])
    assert min(r for r in range(101) if feasible([0,40,0],single,r,hold=[2]))==20
    assert w([20,50,0],single,20,[0,1,2],0)==2
    assert w([20,50,20,50],single+[(2,3,0)],20,[0,1,2,3],1)==2
    assert w([20,50,20,50],single+[(2,3,0)],20,[0,1,2,3],0,False) is None
    x=[20,20,50,0]; q=[0,1,3]; links=[(0,2,0),(1,2,0)]
    assert d(x,links,20,q) and w(x,links,20,q,1)>0
    assert all(w(x,[edge],20,q,1)==0 for edge in links)
    bare=F(1,2)*(1+F(1,10**7)); residual=F(1,10**7)
    assert bare>F(1,2)+F(1,10**9) and residual<=F(1,10**6) and bare-residual<F(1,2)
    print('PASS: exact boundary, cap, zero budget, duplicate, weighted paths, components, contracts, forest and dual examples')
if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    run()
