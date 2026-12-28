"""Independent flow certificate verification, no max-flow."""
from fractions import Fraction as F
import json
from pathlib import Path
def check(n,E,y):
 d=[sum(i in e for e in E) for i in range(n)]
 score=lambda e:sum(d[i] for i in e)
 s=min(map(score,E));T={frozenset(e) for e in E if score(e)==s}
 if 'cut' in y:
  # Reconstruct component ratios from parity reachability, no solver
  z=[]
  for i in range(n):
   seen={(i,0)}
   while True:
    more={(w,1-p) for v,p in seen for e in E if v in e for w in e if w!=v}
    if more<=seen:break
    seen|=more
   z.append(F(sum(p for _,p in seen),len(seen)))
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
