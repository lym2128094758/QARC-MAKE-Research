"""Mathematical tests only. Solve the count-vector game from scratch by LP."""
from pathlib import Path
import sys,time,itertools,json,hashlib
from fractions import Fraction as F
import numpy as np
from scipy.optimize import linprog
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H))
from capacity import formula
if not __debug__:raise RuntimeError('assertions required')
def shapes(n,start=(1,1)):
    if not n:yield ();return
    for h in range(start[0],n+1):
        for t in range(1,h+1):
            if (h,t)<start:continue
            for rest in shapes(n-h,(h,t)):yield ((h,t),)+rest
def verify(g,r):
    count,p,u,x,opt=formula(g,r)
    types=[t for t in itertools.product(*(range(c+1) for _,c in g)) if sum(t)==r]
    X=np.array(types,dtype=float);n=len(types)
    # payoff for each orbit if the other player picks a pure comparator in another orbit
    dist=2*(r-(X/np.array([h for h,m in g]))@X.T)
    if n==1:
        assert abs(float(opt)-dist[0,0])<1e-8
    else:
        res=linprog(np.r_[np.zeros(n),1],A_ub=np.c_[dist,-np.ones(n)],b_ub=np.zeros(n),
            A_eq=[[1]*n+[0]],b_eq=[1],bounds=[(0,None)]*n+[(None,None)],method='highs')
        assert res.success and abs(res.fun-float(opt))<1e-7,(g,r,opt,res.fun)
        assert abs(np.max(dist@res.x[:-1])-np.min(-res.ineqlin.marginals@dist))<1e-7
    # enumerate every action from the unconstrained ground set and filter by capacities
    groups=[];at=0
    for h,m in g:groups.append(set(range(at,at+h)));at+=h
    arms=[a for a in map(set,itertools.combinations(range(at),r)) if all(len(a&b)<=cap for b,(_,cap) in zip(groups,g))]
    assert len(arms)==count and max(F(sum(len(a^b) for a in arms),count) for b in arms)==u
    return n
if __name__=='__main__':
    start=time.perf_counter();stats={}
    for k in range(1,9):
        m=n=z=0
        for shape in shapes(k):
            g=tuple(sorted(shape,key=lambda v:-F(v[1],v[0])))
            m+=1
            for r in range(sum(cap for h,cap in g)+1):
                types=verify(g,r)
                n+=1;z+=types>1
        stats[k]=[m,n,z]
    print('finite proof tests only, k: [group shapes, games, nontrivial LPs]',stats)
    print('totals',np.array(list(stats.values())).sum(0).tolist(),'seconds',time.perf_counter()-start)
