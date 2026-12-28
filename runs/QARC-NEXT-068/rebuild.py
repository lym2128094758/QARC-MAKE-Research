import numpy as np,sys,json,itertools as it,time
from pathlib import Path
from fractions import Fraction as F
from collections import Counter
from scipy.optimize import linprog
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'QARC-NEXT-070'))
from classify import solve
if not __debug__:raise RuntimeError
def canon(X):
 rows=[tuple(sorted(tuple(row[i] for i in p) for row in X)) for p in it.permutations(range(X.shape[1]))]
 return min(min(rows),min(tuple(sorted(tuple(1-x for x in z) for z in y)) for y in rows))
def lp(A):
 m=len(A)
 res=linprog([0]*m+[1],np.c_[A.T,-np.ones(A.shape[1])],np.zeros(A.shape[1]),[[1]*m+[0]],[1],bounds=[(0,None)]*m+[(None,None)])
 assert res.success
 return res
def run(k,out):
 c=Counter();classes={};ties=0;maxerr=0;support=Counter()
 truth=np.array(list(it.product([0,1],repeat=k)))
 for r in range(k+1):
  pool=truth[truth.sum(1)==r]
  for size in range(1,len(pool)+1):
   for J in it.combinations(range(len(pool)),size):
    X=pool[list(J)]
    masks=(X@(1<<np.arange(k))).tolist()
    loss=np.sum(X[:,None,:]*truth+(1-X[:,None,:])*(1-truth),axis=2)
    regret=loss-loss.min(0)
    A=lp(regret);x=solve(masks,k);v=F(x['lo'])
    # Exact semantic upper and lower against every possible truth, including non-comparator truths.
    p,q=[[F(t) for t in x[j]] for j in ('p','q')]
    comp=[np.where((truth==1-row).all(1))[0].item() for row in X]
    assert max(p@regret)==min(regret[:,comp]@q)==v
    assert abs(A.fun-float(v))<1e-8
    maxerr=max(maxerr,abs(A.fun-float(v)),x['residual'])
    Y=X[:,np.ptp(X,axis=0)>0];n=Y.shape[1];B=Y@Y.T;s=B.sum(0);T=B[:,s==min(s)]
    C=linprog(np.zeros(T.shape[1]),A_eq=np.vstack([T,np.ones(T.shape[1])]),b_eq=[min(s)/size]*size+[1])
    ok=x['status']=='optimal-uniform';assert C.status in (0,2) and C.success==ok
    if ok:
     w=[F(float(t)).limit_denominator(10000) for t in C.x]
     assert min(w)>=0 and sum(w)==1 and all(t==F(int(min(s)),size) for t in T@w)
    assert k>4 or ok
    if n==5:assert ok==bool(np.ptp(s)==0)
    c[n]+=1
    if n==k:
     key=canon(Y);classes[key]=ok;support[sum(t>0 for t in p)]+=1
     # Range of each coordinate on the entire optimal face
     alt=None
     for j in range(size):
      for sign in [-1,1]:
       f=np.zeros(size);f[j]=sign
       u=linprog(f,regret.T,[float(v)]*regret.shape[1],[[1]*size],[1])
       assert u.success
       if abs(u.x[j]-float(p[j]))>1e-8:
        z=[F(float(t)).limit_denominator(10000) for t in u.x]
        assert min(z)>=0 and sum(z)==1 and max(z@regret)==v
        alt=list(map(str,z));break
      if alt:break
     ties+=int(alt is not None);x['alternative']=alt
    x['optional']=n;x['normalized']=str(v/k)
    out.write(json.dumps(x)+'\n')
 return dict(total=sum(c.values()),optional=dict(c),classes=len(classes),optimal_types=sum(classes.values()),optimal_labelled=None,support=dict(support),multiple_primal=ties,max_residual=maxerr)
if __name__=='__main__':
 start=time.perf_counter()
 with (H/'small.jsonl').open('w') as f:
  d={k:run(k,f) for k in range(1,6)}
 rows=list(map(json.loads,(H/'small.jsonl').read_text().splitlines()))
 for k,v in d.items():
  v['optimal_labelled']=sum(x['n']==x['optional']==k and x['status']=='optimal-uniform' for x in rows)
  print(k,v)
 assert d[5]['classes']==23 and d[5]['optimal_types']==4 and d[5]['optimal_labelled']==48
 old=json.loads((H.parent/'QARC-NEXT-066/result.json').read_bytes())
 for y in old['classes']:
  x=next(x for x in rows if x['n']==5 and set(x['a'])==set(y['masks']))
  assert F(x['normalized'])==F(y['optimum']) and F(x['u'])/5==F(y['uniform'])
 (H/'summary.json').write_text(json.dumps(d,indent=2))
 print('PASS',time.perf_counter()-start)
