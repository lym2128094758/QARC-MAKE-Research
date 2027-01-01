"""Exact thresholds from a numerically certified least squares DAG projection, plus legacy track."""
import sys
from pathlib import Path
H=Path(__file__).resolve().parent;sys.path.insert(0,str(H.parents[1]))
from qarc_core.study import *
from scipy.optimize import linprog
def project(s,E):
 # cyclic dual coordinate ascent: a nonnegative multiplier per original edge
 x=list(s);lam=[0.]*len(E)
 for it in range(5000):
  delta=0.
  for j,(a,b) in enumerate(E):
   v=max(-lam[j],(x[b]-x[a])/2)
   x[a]+=v;x[b]-=v;lam[j]+=v;delta=max(delta,abs(v))
  if delta<1e-12:break
 residual=max(max(x[b]-x[a],abs(lam[j]*(x[b]-x[a]))) for j,(a,b) in enumerate(E))
 assert residual<1e-9
 return x,it,residual
z=read(93);E=z['edges'];g=[];legacy=[];by={}
for i,s,y in data(z):
 by[i]=y
 x,it,r=project(s,E);b=[v>=T for v in x];d=[j for j,v in enumerate(s) if (v>=T)!=b[j]]
 if len(d)>8 or violations(b,E):d=[];b=[v>=T for v in s]
 g.append(dict(rank=i,iterations=it,kkt=r,edits=len(d),residual=len(violations(b,E)),**metrics(b,y,d)))
table(H/'isotonic.csv',g)
print('projection',max(a['kkt'] for a in g),{k:sum(a[k] for a in g) for k in ['gain','harm','deleted_true']},sum(a['edits']>0 for a in g))
for row in csv.DictReader((stage(93)/'visual-rows.csv').open()):
 k=int(row['k']);A=list(map(int,row['actions'].split('.')));q=list(map(int,row['query'].split('.')));y=by[int(row['rank'])]
 m=len(A);D=np.array([[(a^b).bit_count()/k for b in A] for a in A])
 p=linprog([0]*m+[1],np.c_[D,-np.ones(m)],np.zeros(m),[np.r_[np.ones(m),0]],[1])
 assert p.success and abs(p.fun-float(row['R_opt']))<1e-8 and abs(D.mean(1).max()-float(row['R_uniform']))<1e-8
 loss=np.array([sum(int(y[j]==1) for t,j in enumerate(q) if j in y and a>>t&1) for a in A])
 legacy.append(dict(rank=row['rank'],k=k,b=row['b'],size=m,first_lost=loss[0],uniform_lost=loss.mean(),minimax_lost=p.x[:-1]@loss,oracle_lost=loss.min(),regret=p.fun))
table(H/'legacy.csv',legacy)
print('legacy query track',len(legacy),{k:sum(a[k] for a in legacy) for k in ['first_lost','uniform_lost','minimax_lost','oracle_lost']})
