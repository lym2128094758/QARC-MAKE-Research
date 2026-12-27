"""A separate exact integer min-cost circulation for the L1 value. No scipy or LP calls."""
import gzip,json,sys,os,time
import numpy as np,networkx as nx
from pathlib import Path
W=Path(__file__).resolve().parent.parent/'QARC-NEXT-058'
def obj(X,Q,t,E,S):
 g=nx.DiGraph();r=-1
 for u,v in E:g.add_edge(u,v,weight=S//10)
 for i,x in enumerate(X):
  # A unit of marginal slope in each direction, and an independent [0,1] range.
  if i in Q:
   g.add_edge(r,i,weight=S);g.add_edge(i,r,weight=0)
   a=i+len(X);g.add_edge(r,a,weight=x,capacity=1);g.add_edge(a,i,weight=0)
   g.add_edge(i,a,weight=0);g.add_edge(a,r,weight=-x,capacity=1)
  else:
   g.add_edge(r,i,weight=min(S,x+t));g.add_edge(i,r,weight=-max(0,x-t))
 val,flow=nx.network_simplex(g)
 for u in g:
  assert sum(flow[v][u] for v in g.predecessors(u))==sum(flow[u].values())
 assert val==nx.cost_of_flow(g,flow)
 # Residual potentials give a primal witness.
 h=nx.DiGraph();h.add_nodes_from(g)
 def put(u,v,w):
  if not h.has_edge(u,v) or h[u][v]['weight']>w:h.add_edge(u,v,weight=w)
 for u,v,a in g.edges(data=True):
  if flow[u][v]<a.get('capacity',float('inf')):put(u,v,a['weight'])
  if flow[u][v]:put(v,u,-a['weight'])
 d=nx.single_source_bellman_ford_path_length(h,r)
 assert all(0<=d[i]<=S and (i in Q or abs(x-d[i])<=t) for i,x in enumerate(X))
 assert all(d[v]-d[u]<=S//10 for u,v in E)
 assert -val==sum(abs(d[j]-X[j]) for j in Q)
 return -val
if __name__=='__main__':
 assert __debug__
 z=json.load(gzip.open(W/'control.json.gz'));S=z['unit'];X=np.load(W/'clean.npz')['scores'].astype(float)
 r=json.load(gzip.open(W/'l1.json.gz'));rows=[];start=time.time()
 for case in r:
  i=case['image_index'];Q=z['rows'][i][-1];x=[round(v*S) for v in X[i].tolist()];t=round(case['tau']*S)
  value=obj(x,Q,t,z['edges'],S);assert value>3*S//20
  rows.append([i,t,value])
 p=Path(__file__).with_name('network.json')
 if '--record' in sys.argv:p.write_text(json.dumps(rows,indent=1),encoding='utf8')
 else:assert rows==json.loads(p.read_bytes())
 print('PASS network simplex',len(rows),min(v[2] for v in rows)/S,round(time.time()-start,2))
