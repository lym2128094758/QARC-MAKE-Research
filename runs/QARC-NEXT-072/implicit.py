"""Zero edit budget. No enumeration of minimum covers in inference."""
from pathlib import Path
import networkx as nx,itertools as it,json,gzip,csv,sys,time,collections
from fractions import Fraction as F
H=Path(__file__).resolve().parent;R=H.parent
sys.path.insert(0,str(R/'QARC-NEXT-046'))
from frontier import paths,S
if not __debug__:raise RuntimeError
def pair(G):
 if not nx.is_bipartite(G):return None
 L={v for v,c in nx.bipartite.color(G).items() if c};M=nx.bipartite.maximum_matching(G,top_nodes=L)
 A,B=[nx.bipartite.to_vertex_cover(G,M,top_nodes=T) for T in (L,set(G)-L)]
 assert len(A)==len(B)==len(M)//2 and all(i in C or j in C for C in [A,B] for i,j in G.edges)
 return A,B,len(A-B)
def forest(G):
 # DP triples: cover size, count and per-position sums over optimum assignments.
 if not G:return 1,0,0
 if not nx.is_forest(G):return None
 order=[];kids={i:[] for i in G};roots=[];seen=set()
 for i in G:
  if i in seen:continue
  roots.append(i);seen.add(i);queue=[i]
  for j in queue:
   order.append(j)
   for k in G[j]:
    if k not in seen:seen.add(k);kids[j].append(k);queue.append(k)
 def merge(x,y):
  a,b,d=x;c,e,f=y
  return a+c,b*e,{**{i:t*e for i,t in d.items()},**{i:t*b for i,t in f.items()}}
 def best(x,y):
  a,b,d=x;c,e,f=y
  if a!=c:return x if a<c else y
  return a,b+e,{i:d[i]+f[i] for i in d}
 def dp(w):
  table={}
  for j in reversed(order):
   for take in (0,1):
    v=(take*w.get(j,1),1,{j:take})
    for k in kids[j]:v=merge(v,table[k,1] if not take else best(table[k,1],table[k,0]))
    table[j,take]=v
  ans=(0,1,{})
  for i in roots:ans=merge(ans,best(table[i,0],table[i,1]))
  return ans
 r,m,d=dp({});K=len(G)*m+1
 cost=dp({i:K+d[i] for i in G})[0]-K*r
 return m,r,2*(r-F(cost,m))
def brute():
 # independent subset test on every bipartite atlas graph of order <=7
 count=trees=0
 for G in nx.graph_atlas_g():
  if not G or not nx.is_bipartite(G):continue
  A,B,v=pair(G);count+=1
  covers=[set(J) for J in it.combinations(G,len(A)) if all(i in J or j in J for i,j in G.edges)]
  assert A&B==set.intersection(*covers) and A|B==set.union(*covers)
  assert all(len(C^A)+len(C^B)==2*v for C in covers)
  if nx.is_forest(G):
   trees+=1
   assert forest(G)==(len(covers),len(A),max(F(sum(len(C^D) for D in covers),len(covers)) for C in covers))
 print('atlas',count,trees)
def real():
 counts=collections.Counter();rows=[]
 for stage in ['045','050']:
  p=R/('QARC-NEXT-'+stage)
  graphs=json.loads((p/'graphs.json').read_bytes())
  P={ax:paths(len(z),e) for ax,(z,e) in graphs.items()}
  with (R/'QARC-NEXT-051'/(stage+'-marginal.csv')).open() as f:ref={(int(a['index']),int(a['k'])):a for a in csv.DictReader(f) if a['b']=='0'}
  for t,x in enumerate(map(json.loads,gzip.open(p/'contracts.gz'))):
   s=x['s'];ax=x['axis'];ids=graphs[ax][0];rank=sorted(range(len(s)),key=lambda j:(-s[j],ids[j]))
   gaps=[({i,j},s[j]-s[i]-h*(S//10)) for i,j,h in P[ax] if s[j]-s[i]>h*(S//10)]
   assert all(g<=2*(S//5) for _,g in gaps)
   for k in [5,8,16,32]:
    a=ref.pop((t,k));Q=set(rank[:k])
    fixed=set().union(*(e&Q for e,g in gaps if g>S//5))
    G=nx.Graph();G.add_nodes_from(Q-fixed);G.add_edges_from(tuple(e) for e,g in gaps if e<=Q-fixed)
    z=pair(G);counts['all']+=1
    if z is None:counts['outside']+=1;rows.append([stage,t,k,'nonbip','','','','','']);continue
    A,B,v=z;counts['bip']+=1;counts['nontrivial']+=int(v>0)
    assert len(A)+len(fixed)==int(a['r']) and abs(float(a['minimax_norm'])-v/k)<1e-7
    dp=forest(G)
    if dp:
     m,r,u=dp
     assert r==len(A) and m==int(a['upper'])==int(a['lower']) and abs(float(a['uniform_norm'])-float(u/k))<1e-7
     counts['forest']+=1;counts['forest_ties']+=int(m>1);counts['strict']+=int(u>v)
    mask=lambda C:sum(1<<i for i,j in enumerate(rank[:k]) if j in C|fixed)
    rows.append([stage,t,k,'forest' if dp else 'bip',mask(A),mask(B),str(F(v,k)),dp[0] if dp else '',str(dp[2]/k) if dp else ''])
  assert not ref
 with (H/'implicit.csv').open('w',newline='') as f:
  w=csv.writer(f);w.writerow('stage index k scope A B optimum actions uniform'.split());w.writerows(rows)
 print(counts)
if __name__=='__main__':
 t=time.perf_counter();brute();real();print(time.perf_counter()-t)
