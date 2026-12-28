"""Solver-free verifier for equalization or separation."""
from fractions import Fraction as F
from pathlib import Path
import json
def verify(a,n,y):
 if not a or len(set(a))!=len(a) or len({t.bit_count() for t in a})!=1 or min(a)<0 or max(a)>=1<<n:return False
 def dot(t,v):return sum(b for i,b in enumerate(v) if t>>i&1)
 d=[sum(t>>i&1 for t in a) for i in range(n)]
 s=[dot(t,d) for t in a];l=min(s)
 if y['kind']=='constant':return l==max(s)
 z=[F(0)]*n;mass=F(0)
 for j,w in y['pairs']:
  if not 0<=j<len(a):return False
  w=F(w);mass+=w
  if y['kind']=='equal' and (s[j]!=l or w<0):return False
  for i in range(n):z[i]+=w*((a[j]>>i&1)-((a[0]>>i&1) if y['kind']=='separate' else 0))
 if y['kind']=='equal':return mass==1 and all(dot(t,z)==F(l,len(a)) for t in a)
 return y['kind']=='separate' and all(dot(t,z)>0 for t,v in zip(a,s) if v==l)
if __name__=='__main__':
 H=Path(__file__).resolve().parent;N=0;src={}
 for line in (H/'sparse.jsonl').open():
  y=json.loads(line);n=y['n']
  if n not in src:src[n]=(H.parent/f'QARC-NEXT-070/n{n}r3.jsonl').read_text().splitlines()
  if not verify(json.loads(src[n][y['line']])['a'],n,y):raise ValueError(y)
  N+=1
 print('verified',N)
