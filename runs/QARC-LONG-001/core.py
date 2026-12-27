"""Independent path and edge solvers for the frozen four-label contract."""
from itertools import combinations
import numpy as np

from io_long import SCALE, EPS


RELEASE=np.array(sorted(range(16),key=lambda b:(b.bit_count(),b)))


def maps(queries,n):
    result=np.zeros((len(queries),n),dtype=np.int64)
    result[np.arange(len(result))[:,None],queries]=1<<np.arange(4)
    return result


def path_solve(graph,s,q,tau,eps):
    """Exact feasible release mask bitset using path interval feasibility."""
    bits=maps(q,graph.n)
    low=np.maximum(s-tau,0)
    high=np.minimum(s+tau,SCALE)
    bg=(bits==0)
    fl=np.where(bg,low,0)
    fh=np.where(bg,high,SCALE)
    a,b=graph.path_left,graph.path_right
    cost=(graph.path_gap//EPS)*eps
    # No directed path remains (possible on tiny induced graphs).
    denom=np.all(low[:,b]<=high[:,a]+cost,axis=1)
    aa,bb=bits[:,a],bits[:,b]
    left=np.take(fh,a,axis=1)
    right=np.take(fl,b,axis=1)
    kill=(right>left+cost).any(axis=1)
    need=np.zeros(len(s),dtype=np.int64)
    for conflict,req in ((right>s[:,a]+cost,aa),(s[:,b]>left+cost,bb)):
        need |= np.bitwise_or.reduce(np.where(conflict,req,0),axis=1)
    both=(aa!=0)&(bb!=0)&(s[:,b]>s[:,a]+cost)
    feasible=np.repeat((~kill)[:,None],16,axis=1)
    for mask in range(16):
        feasible[:,mask]&=((need&mask)==need)&~(both&((aa|bb)&mask==0)).any(axis=1)
    return denom,feasible


def edge_solve(graph,s,q,tau,eps,lo_limit=0,hi_limit=SCALE):
    """Raw-edge propagation for every release subset, vectorized over units."""
    low=np.maximum(s-tau,lo_limit)
    high=np.minimum(s+tau,hi_limit)
    def propagate(hi):
        hi=hi.copy()
        for a,b in graph.levels:
            np.minimum.at(hi,(slice(None),b),hi[:,a]+eps)
        return hi
    denom=np.all(low<=propagate(high),axis=1)
    feasible=np.empty((len(s),16),dtype=bool)
    i=np.arange(len(s))
    idx=i[:,None],q
    for mask in range(16):
        lo,hi=low.copy(),high.copy()
        lo[idx]=lo_limit
        hi[idx]=hi_limit
        for j in range(4):
            if not mask&(1<<j):
                col=i,q[:,j]
                lo[col]=hi[col]=s[col]
        feasible[:,mask]=np.all(lo<=propagate(hi),axis=1)
    return denom,feasible


def opt(feasible):
    valid=feasible[:,RELEASE]
    found=valid.any(axis=1)
    values=np.array([int(m).bit_count() for m in RELEASE])
    optimum=np.where(found,values[valid.argmax(axis=1)],-1)
    masks=(feasible & (np.array([i.bit_count() for i in range(16)])[None,:]==optimum[:,None]))
    return optimum,(masks*(1<<np.arange(16))).sum(axis=1)


def edges_stats(graph,s,tau,eps):
    a,b=graph.parent,graph.child
    paths=(s[:,graph.path_right]-s[:,graph.path_left]-(graph.path_gap//EPS)*eps)
    direct=s[:,b]-s[:,a]-eps
    worst=paths.argmax(axis=1)
    return np.where(direct.max(axis=1)>2*tau,2,np.where(paths.max(axis=1)>2*tau,1,0)),worst


def top(s,axis):
    lookup=np.argsort(axis)
    return lookup[np.argsort(-s[:,lookup],axis=1,kind='stable')[:,:4]]
