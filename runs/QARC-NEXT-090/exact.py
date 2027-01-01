"""Exact rational checks for the public and hidden one-bit games. No optimizer."""
from fractions import Fraction as F
from pathlib import Path
import json,csv,itertools,collections
D=Path(__file__).resolve().parent;S=D.parent/'QARC-NEXT-092'
def vec(d,m):
 x=[F()]*m
 for i,p in d.items():assert 0<=int(i)<m and F(p)>0;x[int(i)]=F(p)
 return x
def dot(a,b):return sum((x*y for x,y in zip(a,b) if x and y),F())
def check(A,n,e,rec,idx,mode):
 val,x,y=rec;m=len(A);p=vec(x,m*2*len(idx));q=vec(y,1<<n)
 assert sum(q)==1
 B=[p[j:j+m] for j in range(0,len(p),m)]
 assert all(sum(a)==sum(b) for a,b in zip(B[::2],B[1::2])) and sum(map(sum,B[::2]))==1
 if mode=='uniform':assert all(sum(a)*len(idx)==1 for a in B)
 L=loss(A,n)
 costs=[F() for _ in L];low=[]
 for j,i in enumerate(idx):
  minima=[]
  for b in (0,1):
   w=[e if (t>>i&1)!=b else 1-e for t in range(len(L))]
   costs=[u+v*dot(l,B[2*j+b]) for u,v,l in zip(costs,w,L)]
   minima.append(min(dot(col,[a*b for a,b in zip(q,w)]) for col in zip(*L)))
  low.append(sum(minima))
 lower=min(low) if mode!='uniform' else sum(low)/len(low)
 assert lower==max(costs) and abs(float(lower)-val)<1e-8,(A,n,e,mode,idx,lower,max(costs),val)
 return lower
def loss(A,n):
 rows=[[n-(a^t).bit_count() for a in A] for t in range(1<<n)]
 return [[x-min(row) for x in row] for row in rows]
def special(A,n):
 # kept edges have two central vertices joined and m independent leaves
 pairs=[((1<<n)-1)^a for a in A]
 if n<5 or not all(p.bit_count()==2 for p in pairs):return []
 c=[i for i in range(n) if sum(a>>i&1 for a in pairs)==n-1]
 return c if len(c)==2 and len(pairs)==2*n-3 else []
def validate():
 summary={};N=0;extra=[];problem=[]
 for f in sorted((S/'cert').glob('*.json')):
  g=json.loads(f.read_bytes());n=g['n'];A=g['A'];m=len(A);L=loss(A,n);p=vec(g['p'],m);q=vec(g['q'],1<<n)
  base=max(dot(row,p) for row in L)
  assert sum(p)==sum(q)==1 and min(dot(col,q) for col in zip(*L))==base
  th=[]
  for i,pos in enumerate(g['positions']):
   vals=[(F(e),check(A,n,F(e),r,[i],'fixed')) for e,r in pos.items() if e!='numerical_bracket'];N+=len(vals)
   assert vals==sorted(vals) and all(x[1]<=y[1] for x,y in zip(vals,vals[1:])) and vals[-1][1]==base
   if vals[0][1]==base:th.append('0');continue
   if i in special(A,n):th.append(str(F(1,n-2)));continue
   assert vals[-2][1]<base
   x=vec(pos['0.49'][1],2*m);u=[(a+b)/2 for a,b in zip(x[:m],x[m:])]
   if max(dot(row,u) for row in L)==base:th.append('1/2');continue
   th.append('near');problem.append((f.stem,i))
  for mode in ['hidden','uniform']:
   for e,rec in g[mode].items():check(A,n,F(e),rec,list(range(n)),mode);N+=1
  summary['.'.join(map(str,A))]=th
  print(f.stem,n,m,th,flush=True)
 print('verified',N,'open',problem)
 (D/'thresholds.json').write_text(json.dumps(summary,indent=1))
if __name__=='__main__':validate()
