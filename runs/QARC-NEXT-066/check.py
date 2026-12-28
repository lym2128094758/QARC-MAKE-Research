"""Exploratory audit. Run from the repository with Python 3.12 and scipy."""
from pathlib import Path
import csv, gzip, json, itertools as it, hashlib
from collections import Counter
from functools import lru_cache
from fractions import Fraction as F
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

if not __debug__: raise RuntimeError("assertions required")
base=Path(__file__).resolve().parents[1]
digests={}
def read(name):
    p=base/('QARC-NEXT-'+name)
    digests[name]=hashlib.sha256(p.read_bytes()).hexdigest()
    return p

bits=range(5)
def bitmask(s): return sum(1<<i for i in s)
def reduce_family(A):
    # Complement size-three actions after dropping fixed coordinates.
    common=31
    for a in A: common &= a
    optional=bitmask(i for i in bits if any((a^A[0])>>i&1 for a in A))
    size=(A[0]^common).bit_count()
    return optional.bit_count(),tuple(sorted(a^common^(optional if size>optional.bit_count()/2 else 0) for a in A))

@lru_cache(None)
def canonical(A):
    return min(tuple(sorted(bitmask(p[i] for i in bits if a>>i&1) for a in A)) for p in it.permutations(bits))

def rational(z):
    return [F(float(x)).limit_denominator(100000) for x in z]

@lru_cache(None)
def game(A):
    # Full distance game. Check both sides exactly after reconstructing rationals.
    n=len(A)
    D=np.array([[(a^b).bit_count() for b in A] for a in A])
    sol=linprog([0]*n+[1],np.c_[D,-np.ones(n)],np.zeros(n),[[1]*n+[0]],[1],bounds=[(0,None)]*n+[(None,None)],method='highs')
    assert sol.success
    p=rational(sol.x[:-1])
    q=rational(-sol.ineqlin.marginals)
    assert sum(p)==sum(q)==1 and min(p+q)>=0
    def pay(w):
        return [sum(int(x)*y for x,y in zip(row,w)) for row in D]
    opt=max(pay(p))
    assert opt==min(pay(q))
    uni=F(int(max(D.sum(axis=1))),n)
    # Independent feasibility test on the least-overlap columns.
    X=np.array([[(a>>i)&1 for i in bits] for a in A])
    B=X@X.T
    sums=B.sum(axis=0)
    J=np.where(sums==sums.min())[0]
    C=B[:,J]
    eq=np.vstack([C[1:]-C[0],np.ones(len(J))])
    test=linprog(np.zeros(len(J)),A_eq=eq,b_eq=[0]*(n-1)+[1],method='highs')
    assert test.status in [0,2] and test.success==(uni==opt)
    if test.success:
        w=rational(test.x)
        assert sum(w)==1 and min(w)>=0
        assert len({sum(int(x)*y for x,y in zip(row,w)) for row in C})==1
    return uni,opt

def abstract():
    types={}
    counts=Counter()
    for r in range(6):
        pool=[a for a in range(32) if a.bit_count()==r]
        for m in range(1,len(pool)+1):
            for A in it.combinations(pool,m):
                u,H=reduce_family(A)
                K=canonical(H)
                v,z=game(K)
                if u<5: assert v==z
                counts['all']+=1
                if u==5:
                    counts['five']+=1
                    counts['five_fail']+=int(v>z)
                    types[K]=(str(v/5),str(z/5))
    counts['types']=len(types)
    counts['types_fail']=sum(a!=b for a,b in types.values())
    # Direct labelled-family enumeration, without quotienting.
    total=failed=0
    for r in range(1,5):
        pool=list(it.combinations(bits,r))
        for m in range(1,len(pool)+1):
            for rows in it.combinations(pool,m):
                deg=[sum(i in a for a in rows) for i in bits]
                if min(deg)==0 or max(deg)==m: continue
                total+=1
                constant=len({sum(deg[i] for i in a) for a in rows})==1
                u,v=types[canonical(reduce_family(tuple(map(bitmask,rows)))[1])]
                assert constant==(u==v)
                failed+=int(not constant)
    assert (total,failed)==(counts['five'],counts['five_fail'])
    return counts,types

def replay():
    counts=Counter()
    examples=Counter()
    S=25*2**40
    for stage in ['045','050']:
        data=json.loads(read(stage+'/graphs.json').read_bytes())
        ref={(int(x['index']),int(x['b'])):x for x in csv.DictReader(read('051/'+stage+'-marginal.csv').open()) if x['k']=='5'}
        paths={}
        for axis,(ids,edges) in data.items():
            n=len(ids)
            u,v=zip(*edges)
            dist=shortest_path(csr_matrix((np.ones(len(u)),(u,v)),shape=(n,n)),directed=True,unweighted=True)
            paths[axis]=[(int(i),int(j),int(dist[i,j])) for i,j in zip(*np.where((dist>0)&(dist<np.inf)))]
        for i,item in enumerate(map(json.loads,gzip.open(read(stage+'/contracts.gz')))):
            ax=item['axis']
            s=item['s']
            rank=sorted(range(len(s)),key=lambda j:(-s[j],data[ax][0][j]))[:5]
            pos={j:1<<t for t,j in enumerate(rank)}
            # Each path needs endpoint slack covering its score excess.
            rules=[]
            for a,b,h in paths[ax]:
                gap=s[b]-s[a]-h*(S//10)
                if gap<=0: continue
                assert gap<=2*(S//5)
                x,y=pos.get(a,0),pos.get(b,0)
                rules.append((x|y, int(gap>S//5)+1-int(not x)-int(not y)))
            cost={}
            for R in range(32):
                cost[R]=min((E.bit_count() for E in range(32) if not E&R and
                    all(E&pair or (R&pair).bit_count()>=need for pair,need in rules)),default=6)
            failed_here=False
            for b in range(4):
                r=min(R.bit_count() for R in cost if cost[R]<=b)
                A=tuple(R for R in cost if cost[R]<=b and R.bit_count()==r)
                u,H=reduce_family(A)
                K=canonical(H)
                v,z=game(K)
                x=ref.pop((i,b))
                assert item['key']==x['key'] and r==int(x['r']) and len(A)==int(x['upper'])==int(x['lower'])
                assert abs(float(x['uniform_norm'])-float(v/5))<1e-7
                assert abs(float(x['minimax_norm'])-float(z/5))<1e-7
                assert int(x['improve'])==int(v>z)
                counts['conditions']+=1
                counts['multiple']+=int(len(A)>1)
                counts['five']+=int(u==5)
                counts['five_fail']+=int(v>z)
                if u==5: examples[K]+=1
                failed_here |= v>z
            counts['vectors']+=1
            counts['affected_vectors']+=int(failed_here)
        assert not ref
    return counts,examples

if __name__=='__main__':
    counts,types=abstract()
    real,examples=replay()
    six=[9,18,36,3,5,6]
    D6=[[(x^y).bit_count() for y in six] for x in six]
    assert [sum(row) for row in D6]==[16]*3+[12]*3
    assert all(sum(row[:3])==8 for row in D6)
    print(json.dumps(dict(abstract=counts,replay=real,inputs=digests,
        classes=[dict(masks=k,uniform=v[0],optimum=v[1],conditions=examples[k]) for k,v in sorted(types.items())]),indent=2))

