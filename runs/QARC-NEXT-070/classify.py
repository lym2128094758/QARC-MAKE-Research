from pathlib import Path
from itertools import combinations,permutations
import sys,json,time,os,math,random,hashlib
import numpy as np,networkx as nx,igraph as ig,psutil
from scipy.optimize import linprog
from fractions import Fraction as F
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'QARC-NEXT-073'))
from audit import check
if not __debug__:raise RuntimeError
def bit(e):return sum(1<<i for i in e)
def valid(a,n):return all(0<sum(b>>i&1 for b in a)<len(a) for i in range(n))
def solve(a,n):
 m=len(a);D=np.array([[(x^y).bit_count() for x in a] for y in a])
 v=linprog([0]*m+[1],np.column_stack((D,-np.ones(m))),np.zeros(m),[[1]*m+[0]],[1],bounds=[(0,None)]*m+[(None,None)])
 assert v.success
 rat=lambda w:[F(float(t)).limit_denominator(10**6) for t in w]
 p,q=rat(v.x[:-1]),rat(-v.ineqlin.marginals)
 z=F(float(v.fun)).limit_denominator(10**6)
 x=dict(a=a,n=n,p=list(map(str,p)),q=list(map(str,q)),lo=str(z),hi=str(z),u=str(F(int(D.sum(1).max()),m)),constant=bool(np.ptp(D.sum(1))==0),iterations=v.nit,residual=abs(float(z)-v.fun))
 x['status']=check(x)
 return x
def graphs(n):
 seen=set()
 for g in nx.graph_atlas_g():
  if len(g)!=n-1:continue
  for t in range(1,1<<(n-1)):
   edges=list(g.edges)+[(i,n-1) for i in range(n-1) if t>>i&1]
   a=sorted(map(bit,edges))
   if not valid(a,n):continue
   G=ig.Graph(n,edges);p=list(np.argsort(G.canonical_permutation()).tolist())
   key=tuple(sorted((1<<p[i])+(1<<p[j]) for i,j in edges))
   if key not in seen:
    seen.add(key);yield list(key),math.factorial(n)//G.count_automorphisms()
def triples():
 pool=list(combinations(range(6),3));ix={e:i for i,e in enumerate(pool)}
 maps=np.array([[1<<ix[tuple(sorted(p[j] for j in e))] for e in pool] for p in permutations(range(6))],dtype=np.int32)
 comp=np.array([ix[tuple(sorted(set(range(6))-set(e)))] for e in pool])
 seen=bytearray(1<<20)
 for t in range(1,1<<20):
  if seen[t]:continue
  ids=[i for i in range(20) if t>>i&1]
  orb=set(maps[:,ids].sum(1).tolist()+maps[:,comp[ids]].sum(1).tolist())
  for j in orb:seen[j]=1
  a=[bit(pool[i]) for i in ids]
  if valid(a,6):yield a,len(orb)
def sampled(n):
 pool=list(map(bit,combinations(range(n),3)));seen=set()
 for seed in range(30):
  rng=random.Random(67000+n*100+seed)
  for m in [n,2*n,3*n]:
   a=sorted(rng.sample(pool,m))
   if not valid(a,n):continue
   g=ig.Graph(n+m,[(i,n+j) for j,b in enumerate(a) for i in range(n) if b>>i&1])
   p=np.argsort(g.canonical_permutation(color=[0]*n+[1]*m)).tolist()
   key=tuple(sorted(sum(1<<p[i] for i in range(n) if b>>i&1) for b in a))
   if key not in seen:seen.add(key);yield a,1
def run(n,r):
 start=time.perf_counter();name=f'n{n}r{r}';file=H/(name+'.jsonl')
 it=graphs(n) if r==2 else triples() if n==6 and r==3 else sampled(n) if r==3 else [([1<<j for j in range(n)],1)]
 sample=n>6 and r==3
 total=2**math.comb(n,r)-1
 print(name,'candidate',total,'sample',sample,flush=True)
 stats=[0]*8;gap=F(0);example=None;count=0
 with file.with_suffix('.part').open('w') as f:
  for a,w in it:
   x=solve(a,n);x['weight']=w
   f.write(json.dumps(x,separators=(',',':'))+'\n')
   ok=x['status']=='optimal-uniform';eq=x['constant']
   assert ok or not eq
   for i,v in enumerate([1,ok,eq,ok and not eq]):stats[i]+=int(v);stats[4+i]+=w*int(v)
   gap=max(gap,(F(x['u'])-F(x['lo']))/n)
   if not ok and (example is None or len(a)<len(example)):example=a
   count+=1
   if count%500==0:print(name,count,round(time.perf_counter()-start,2),flush=True)
 if not sample:
  # Inclusion-exclusion over always-zero and always-one columns
  exact=sum((-1)**(i+j)*math.comb(n,i)*math.comb(n-i,j)*(2**math.comb(n-i-j,r-j)-1) for i in range(n+1) for j in range(min(n-i,r)+1))
  assert exact==stats[4],(stats,exact)
 file.with_suffix('.part').replace(file)
 d=dict(n=n,r=r,candidates=total,sample=sample,types=stats[:4],labelled=None if sample else stats[4:],max_gap=str(gap),smallest_failure=example,seconds=time.perf_counter()-start,peak=getattr(psutil.Process().memory_info(),'peak_wset',None),sha256=hashlib.sha256(file.read_bytes()).hexdigest())
 file.with_suffix('.json').write_text(json.dumps(d,indent=2));print(d,flush=True)
if __name__=='__main__':
 for n,r in [(6,1),(6,2),(6,3),(7,1),(7,2),(7,3),(8,1),(8,3),(8,2)]:
  if not (H/f'n{n}r{r}.json').exists():run(n,r)

