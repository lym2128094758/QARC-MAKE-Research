"""Best response using local fixed sets, budget convolution, and a restricted zero-sum game.
No global withdrawal list or historical optimum is passed to the optimization routines.
"""
from pathlib import Path
import sys,json,csv,gzip,time,collections,itertools,math
import numpy as np
from scipy.optimize import linprog
W=Path(__file__).resolve().parent;R=W.parent
def build(x,q,dist,b):
 # Validate all-background feasibility, index query nodes in the new order
 n=len(q);at={j:i for i,j in enumerate(q)};need=set();adj=[set() for _ in q];heavy=[set() for _ in q]
 for (i,j),d in dist.items():
  gap=10*(x[j]-x[i])-d*(25<<40)
  if gap<=0:continue
  assert gap<=4*(25<<40)
  severe=gap>2*(25<<40)
  if i in at and j in at:
   u,v=at[i],at[j];adj[u].add(v);adj[v].add(u)
   if severe:heavy[u].add(v);heavy[v].add(u)
  elif severe:need.update(at[v] for v in (i,j) if v in at)
 unseen=set(range(n));blocks=[];visited=0
 while unseen:
  a=min(unseen);unseen.remove(a);C={a};stack=[a]
  while stack:
   z=stack.pop();t=adj[z]&unseen;stack.extend(t);C.update(t);unseen-=t
  if len(C)==1 and a not in need:continue
  cells=collections.defaultdict(set)
  def rec(rem,F,E):
   nonlocal visited
   if len(E)>b:return
   if not rem:
    visited+=1
    if visited>100000:raise OverflowError('component fixed-set limit')
    for k in range(len(E),min(len(C-F),b)+1):
     # k permissions used. E must be released; take the r cheapest of the optional withdrawals.
     r=len(C-F)-k
     cells[k,r].add(tuple(sorted(C-F-E)))
    return
   i=max(rem,key=lambda z:len(adj[z]&rem));rem=rem-{i}
   rec(rem,F,E);rec(rem-adj[i],F|{i},E|heavy[i])
  rec(C-need,set(),set())
  best={k:min(r for kk,r in cells if kk==k) for k,_ in cells}
  blocks.append([(k,r,list(cells[k,r])) for k,r in best.items()])
 def oracle(w):
  # lexicographic fewest withdrawals then minimum w, mask as reproducible final tie
  dp={0:(0,0.,0)}
  for block in blocks:
   nxt={}
   for k,r,opts in block:
    def local(items):
     sel=sorted(items,key=lambda i:(w[i],i))[:r]
     return (sum(w[i] for i in sel),sum(1<<i for i in sel))
    price,m=min(local(items) for items in opts)
    for used,(count,z,g) in dp.items():
     if used+k<=b:
      v=(count+r,z+price,g|m)
      if used+k not in nxt or v<nxt[used+k]:nxt[used+k]=v
   dp=nxt
  return min(dp.values())
 return oracle,visited
def distance(z,p):return sum(1-v if z>>i&1 else v for i,v in enumerate(p))
def play(oracle,k):
 r,_,first=oracle([0]*k);subset=[first];track=[]
 for step in range(1000):
  mat=np.array([[(i^j).bit_count() for j in subset] for i in subset],float);n=len(subset)
  lp=linprog([0]*n+[1],A_ub=np.c_[mat,-np.ones(n)],b_ub=np.zeros(n),A_eq=[[1]*n+[0]],b_eq=[1],bounds=[(0,None)]*n+[(None,None)],method='highs')
  assert lp.success
  mix=lp.x[:-1];dual=-lp.ineqlin.marginals;assert min(mix)>=-1e-7 and min(dual)>=-1e-7 and abs(dual.sum()-1)<1e-7
  X=np.array([[(m>>i)&1 for i in range(k)] for m in subset])
  p=mix@X;d=dual@X
  adv=oracle(p)[2];row=oracle(-d)[2]
  upper=distance(adv,p);lower=distance(row,d)
  assert lower<=lp.fun+1e-7 and lp.fun<=upper+1e-7
  track.append([lower/k,upper/k])
  if upper-lower<=1e-7:
   return dict(r=r,upper=upper/k,lower=lower/k,steps=len(track),pool=len(subset),masks=subset,primal=mix.tolist(),dual=dual.tolist(),progress=track)
  add=[z for z in (adv,row) if z not in subset];assert add
  subset+=sorted(set(add))
 raise RuntimeError('pricing iteration limit')
def paths(graph):
 ax,e=graph;parents=[{} for _ in ax]
 for a,b in e:
  for u,h in [(a,0),*parents[a].items()]:parents[b][u]=min(parents[b].get(u,999),h+1)
 return {(u,v):d for v,row in enumerate(parents) for u,d in row.items()}
def main():
 covered={(z['source'],z['index'],z['k'],z['b']) for z in json.load(gzip.open(R/'QARC-NEXT-046/capacity.json.gz'))['cells']}
 records=[];t=time.time()
 for tag in ['045','050']:
  src=R/('QARC-NEXT-'+tag);graph=json.loads((src/'graphs.json').read_bytes());dist={k:paths(g) for k,g in graph.items()}
  cases=list(map(json.loads,gzip.open(src/'contracts.gz')))
  # Prior solutions read solely as reference outcomes after computation for each selected row.
  for ref in csv.DictReader((W/(tag+'-marginal.csv')).open()):
   i,k,b=map(int,[ref['index'],ref['k'],ref['b']])
   if (tag,i,k,b) in covered:continue
   z=cases[i];s=z['s'];axis=graph[z['axis']][0];q=sorted(range(len(s)),key=lambda j:(-s[j],axis[j]))[:k]
   oracle,visited=build(s,q,dist[z['axis']],b);result=play(oracle,k)
   assert result['r']==int(ref['r']) and abs(result['upper']-float(ref['minimax_norm']))<1e-7
   records.append(dict(tag=tag,index=i,k=k,b=b,visited=visited,total=int(ref['upper']),**result))
  print(tag,len(records),time.time()-t,flush=True)
 assert len(records)==520
 with gzip.GzipFile(str(W/'pricing.gz'),'wb',mtime=0) as f:
  for r in records:f.write(json.dumps(r).encode()+b'\n')
 for key in ['pool','steps','visited','total']:print(key,sum(x[key] for x in records),max(x[key] for x in records))
 print('strict compression',sum(x['pool']<x['total'] for x in records),'max gap',max(x['upper']-x['lower'] for x in records))
if __name__=='__main__':main()
