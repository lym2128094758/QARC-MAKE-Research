from qarc_v2.matching import solve_l0_matching,withdraw_matching
from qarc_v2.model import Hierarchy,Problem
import itertools as it
n=0;fails=0
V=set(range(3))
for flags in it.product(range(2),repeat=3):
 e=[(i,j) for f,(i,j) in zip(flags,[(2,0),(0,1),(2,1)]) if f]
 g=Hierarchy(3,[(i,j,0) for i,j in e])
 grid=[z for z in it.product([0,.5,1],repeat=3) if all(z[i]>=z[j] for i,j in e)]
 for c in it.product([0,.5,1],repeat=3):
  for t in [0,.5]:
   for mask in range(8):
    q={i for i in V if mask>>i&1}; p=Problem(g,c,q,t)
    vals=[[],[],[]]
    for z in grid:
     if any(abs(z[i]-c[i])>t for i in V-q):continue
     m=sum(z[i]!=c[i] for i in q);far=sum(abs(z[i]-c[i])>t for i in q)
     vals[0].append(m)
     for d in [0,1]:
      if far<=d:vals[d+1].append(max(0,m-d))
    ref=[min(v,default=None) for v in vals]
    actual=[r.value for r in [solve_l0_matching(p),withdraw_matching(p,0),withdraw_matching(p,1)]]
    if ref!=actual:
     fails+=1
     if fails<3:print(e,c,t,q,ref,actual)
    n+=1
print(n,fails)
