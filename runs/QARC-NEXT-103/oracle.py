"""Observed-label oracle; predictions never call this module."""
from pathlib import Path
import sys,json,gzip,csv
import numpy as np
from scipy.optimize import milp,LinearConstraint,Bounds
from scipy.sparse import csr_matrix
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parents[1]))
from qarc_core.engine import solve,T
z=json.load(gzip.open(H.parent/'QARC-NEXT-093/visual.json.gz'))
n=len(z['axis']);E=z['edges'];M=np.zeros((len(E),n))
for i,(a,b) in enumerate(E):M[i,a]=-1;M[i,b]=1
def opt(x,c,budget):
 A=csr_matrix(np.vstack([M,1-2*x]))
 r=milp(c,integrality=np.ones(n),bounds=Bounds(0,1),constraints=LinearConstraint(A,-np.inf,np.r_[np.zeros(len(E)),budget-x.sum()]),options={'mip_rel_gap':0})
 if r.status==2:return None
 assert r.success and r.mip_gap<1e-8
 y=np.rint(r.x).astype(int)
 assert max(A@y-np.r_[np.zeros(len(E)),budget-x.sum()])<=0
 return int(c@(x-y))
rows=[]
for r in z['rows']:
 s=np.array(r['s'])/(25*2**40);x=(s>=T).astype(int);known={int(k):v for k,v in r['known'].items()}
 c=np.zeros(n,dtype=int)
 for i,v in known.items():c[i]=1-2*v
 a=solve(s,E,8,'minimum');ds=[t['changed'] for t in a['candidates']]
 def gain(d):return sum(int(c[i]*(2*x[i]-1)) for i in d)
 best=opt(x,c,8);assert (best is None)==(bool(a['conflicts']) and not ds)
 m=min(map(len,ds),default=0)
 row=dict(rank=r['rank'],known=len(known),errors=sum(x[i]!=v for i,v in known.items()),conflicts=len(a['conflicts']),feasible=int(best is not None),minimal_or_keep=max([0]+[gain(d) for d in ds if len(d)==m]),frontier_or_keep=max([0]+[gain(d) for d in ds]),all_or_keep=max(0,best or 0),unlimited_or_keep=max(0,opt(x,c,n)),drop_only_or_keep=max(0,gain([i for i in np.flatnonzero(x) if not all(x[p] for p,j in E if j==i)])) if False else max(0,max([gain(d) for d in ds if all(x[i] for i in d)],default=0)),free_error_cap=min(8,sum(x[i]!=v for i,v in known.items())))
 assert row['minimal_or_keep']<=row['frontier_or_keep']<=row['all_or_keep']<=row['unlimited_or_keep']
 rows.append(row)
with (H/'oracle.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
for g in (rows,[r for r in rows if r['conflicts']]):
 print(len(g),{k:(int(sum(r[k] for r in g)),sum(bool(r[k]) for r in g)) for k in g[0] if k!='rank'})
