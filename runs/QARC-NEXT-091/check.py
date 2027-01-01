"""Read leaf flows, reconstruct decision trees and evaluate an opposing prior independently."""
import json,itertools,math
from pathlib import Path
D=Path(__file__).resolve().parent
def verify(A,n,k,e,c,mode,z):
 T=range(1<<n);truths=[[sum((y>>j&1)==(a>>j&1) for j in range(n)) for a in A] for y in T]
 L=[[(v-min(row))/k for v in row] for row in truths]
 q=[z['prior'].get(str(t),0) for t in T]
 assert min(q)>=0 and abs(sum(q)-1)<1e-7
 depth=1 if mode=='one' else 2
 flows={};risks=[0.]*len(T)
 def prob(h,t):return math.prod(1-e if (t>>i&1)==b else e for i,b in h)
 for h,p in z['leaves']:
  h=tuple(map(tuple,h));assert h not in flows and len(h)<=depth and len({i for i,b in h})==len(h)
  assert all(0<=i<n and b in (0,1) for i,b in h) and min(p.values())>=0
  flows[h]=sum(p.values())
  for t in T:risks[t]+=prob(h,t)*sum(w*(L[t][int(a)]+len(h)*c) for a,w in p.items())
 def node(h,S):
  mass=flows.get(h,0);w=[q[t]*prob(h,t) for t in T]
  val=min(sum(a*b for a,b in zip(col,w)) for col in zip(*L))
  if len(h)<depth:
   for i in S:
    (a,u),(b,v)=[node(h+((i,r),),S-{i}) for r in [0,1]]
    assert abs(a-b)<1e-7
    mass+=a;val=min(val,u+v+c*sum(w))
  return mass,val
 if mode=='batch':
  values=[];mass=0
  for size in range(3):
   for subset in itertools.combinations(range(n),size):
    ms=[];v=c*size
    for bits in itertools.product(range(2),repeat=size):
     h=tuple(zip(subset,bits));ms.append(flows.get(h,0))
     v+=min(sum(q[t]*prob(h,t)*col[t] for t in T) for col in zip(*L))
    assert max(ms)-min(ms)<1e-7
    mass+=ms[0];values.append(v)
  lo=min(values)
 else:mass,lo=node((),set(range(n)))
 assert abs(mass-1)<1e-7 and abs(max(risks)-lo)<1e-7 and abs(lo-z['value'])<1e-7
 return abs(max(risks)-lo)
if __name__=='__main__':
 gaps=[]
 for key,row in json.loads((D/'cert.json').read_bytes()).items():
  name,k,e,c=key.split('/');A=list(map(int,name.split('.')))
  for mode,z in row.items():gaps.append(verify(A,max(A).bit_length(),int(k),float(e),float(c),mode,z))
 print('PASS',len(gaps),'primal dual max residual',max(gaps))
