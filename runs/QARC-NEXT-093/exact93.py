"""Exact rational saddle tests for two returned cases. No solver needed for --check."""
from fractions import Fraction as F
from pathlib import Path
import csv,json,sys
H=Path(__file__).resolve().parent
def certify(A,k,mode,item):
 p={int(i):F(x) for i,x in item[1].items()};q={int(i):F(x) for i,x in item[2].items()};m=len(A)
 assert sum(q.values())==1 and min(q.values())>=0 and min(p.values())>=0
 assert max(p)<2*m*k and max(q)<1<<k and min(p)>=0 and min(q)>=0
 def loss(t,a):
  return F(max((t^x).bit_count() for x in A)-(t^a).bit_count(),k)
 def weight(t,i,b):return F(9 if (t>>i)&1==b else 1,10)
 def mass(i,b,a):return p.get((2*i+b)*m+a,F(0))
 assert sum(mass(i,0,a) for i in range(k) for a in range(m))==1
 dual=[];cost=[F(0)]*(1<<k)
 for i in range(k):
  u=[sum(mass(i,b,a) for a in range(m)) for b in range(2)]
  assert u[0]==u[1] and (mode!='uniform' or u[0]==F(1,k))
  val=0
  for b in range(2):
   val+=min(sum(q[t]*weight(t,i,b)*loss(t,x) for t in q) for x in A)
   for j,x in enumerate(A):
    r=mass(i,b,j)
    if r:
     for t in range(1<<k):cost[t]+=r*weight(t,i,b)*loss(t,x)
  dual.append(val)
 value=min(dual) if mode=='hidden' else sum(dual)/k
 assert value==max(cost)==F(item[0])
 return value
if __name__=='__main__':
 path=H/'exact.json';records={}
 if '--check' in sys.argv:records=json.loads(path.read_bytes())
 else:
  sys.path.insert(0,str(H.parent/'QARC-NEXT-092'));from study import policy,loss,canonical
  for z in csv.DictReader((H/'visual-rows.csv').open()):
   if z['m']!='5':continue
   A=tuple(map(int,z['actions'].split('.')));small,_=canonical(A,6)
   for label,B,k,mode in [('hidden',A,6,'hidden'),('uniform',A,6,'uniform'),('reduced',small,len(_),'uniform')]:
    v,p,q=policy(loss(B,k)/k,.1,range(k),mode)
    records[z['rank']+'-'+label]=[list(B),k,mode,[str(F(v).limit_denominator(10**6)),p,q]]
 assert len(records)==6
 for key,(A,k,mode,item) in records.items():print(key,certify(A,k,mode,item))
 for r in ('200','366'):
  A,k,_,_=records[r+'-reduced']
  assert k==4 and F(records[r+'-reduced'][3][0])*F(k*k,36)+F(6-k,18)==F(43,165)
  assert F(records[r+'-uniform'][3][0])==F(11,45) and F(records[r+'-hidden'][3][0])==F(37,165)
 if '--check' not in sys.argv:
  with path.open('x') as f:json.dump(records,f,indent=1)

