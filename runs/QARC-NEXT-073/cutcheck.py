"""Independent flow certificate verification, no max-flow."""
from fractions import Fraction as F
import json
from pathlib import Path
def check(n,E,y):
 g=[[] for _ in range(n)]
 for i,j in E:g[i].append(j);g[j].append(i)
 d=list(map(len,g))
 score=lambda e:sum(d[i] for i in e)
 s=min(map(score,E));T={frozenset(e) for e in E if score(e)==s}
 if 'cut' in y:
  # Reconstruct component ratios from parity reachability, no solver
  z=[None]*n
  for i in range(n):
   if z[i]!=None:continue
   seen={(i,0)};order=[(i,0)]
   for v,p in order:
    for w in g[v]:
     t=(w,1-p)
     if t not in seen:seen.add(t);order.append(t)
   ratio=F(sum(p for _,p in seen),len(seen))
   for v,p in seen:z[v]=1-ratio if p else ratio
  A=set(y['cut']);B={j for e in T for j in e if any(i in A and i!=j for i in e)}
  return A<=set(range(n)) and sum(z[i] for i in A)>sum(z[j] for j in B)
 z=[F(0)]*n
 for i,j,w in y['q']:
  if frozenset([i,j]) not in T or F(w)<=0:return False
  z[i]+=F(w);z[j]+=F(w)
 return sum(z)==2 and all(z[i]+z[j]==F(s,len(E)) for i,j in E)
if __name__=='__main__':
 H=Path(__file__).resolve().parents[1];files={};count=0
 for s in (H/'QARC-NEXT-071/flow.jsonl').open():
  y=json.loads(s);n=y['n']
  if n not in files:files[n]=(H/(f'QARC-NEXT-070/n{n}r2.jsonl' if n>5 else 'QARC-NEXT-068/small.jsonl')).read_text().splitlines()
  a=json.loads(files[n][y['line']])['a'];E=[tuple(i for i in range(n) if t>>i&1) for t in a]
  if not check(n,E,y):raise ValueError(y)
  count+=1
 print('verified',count)

