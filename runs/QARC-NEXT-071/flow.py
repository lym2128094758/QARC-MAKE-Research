"""Decision only. Integer double cover of the minimum degree-sum subgraph."""
from collections import deque
from pathlib import Path
import json,time
from fractions import Fraction as F
H=Path(__file__).resolve().parent
def decide(n,E):
 if not E or any(i==j or not 0<=i<n or not 0<=j<n for i,j in E):raise ValueError('simple graph required')
 adj=[[] for _ in range(n)]
 for i,j in E:adj[i].append(j);adj[j].append(i)
 d=list(map(len,adj));assert min(d)>0 and len(set(tuple(sorted(e)) for e in E))==len(E)
 s=min(d[i]+d[j] for i,j in E)
 C=[(i,j) for i,j in E if d[i]+d[j]==s]
 color=[-1]*n;b=[0]*n;scale=[0]*n
 for i in range(n):
  if color[i]>=0:continue
  color[i]=0;vs=[i];bip=True
  for j in vs:
   for k in adj[j]:
    if color[k]<0:color[k]=1-color[j];vs.append(k)
    elif color[k]==color[j]:bip=False
  t=sum(color[j] for j in vs)
  for j in vs:
   b[j]=(len(vs)-t if color[j] else t) if bip else 1
   scale[j]=len(vs) if bip else 2
 for i in range(n):
  if not any(d[i]+d[j]==s for j in adj[i]):return dict(cut=[i])
 from scipy.sparse import csr_matrix
 from scipy.sparse.csgraph import maximum_flow,breadth_first_order
 L=2*n;R=L+1
 arcs=[(L,i,b[i]) for i in range(n)]+[(i+n,R,b[i]) for i in range(n)]+[(u,n+v,sum_b) for sum_b in [sum(b)+1] for i,j in C for u,v in [(i,j),(j,i)]]
 I,J,W=zip(*arcs);g=csr_matrix((W,(I,J)),shape=(R+1,R+1),dtype='int64')
 if max(W)>=2**31:raise OverflowError('capacity')
 v=maximum_flow(g,L,R)
 if v.flow_value<sum(b):
  h=g-v.flow;h.eliminate_zeros()
  return dict(cut=[int(i) for i in breadth_first_order(h,L,return_predecessors=False) if i<n])
 Q=v.flow.todok()
 z={(i,j):F(int(Q.get((i,n+j),0)+Q.get((j,n+i),0)),2*scale[i]) for i,j in C}
 t=sum(z.values())
 return dict(q=[[i,j,str(w/t)] for (i,j),w in z.items() if w])
if __name__=='__main__':
 t=time.perf_counter()
 with (H/'flow.jsonl').open('w') as f:
  for n in [5,6,7,8]:
   src=H.parent/'QARC-NEXT-070'/f'n{n}r2.jsonl' if n>5 else H.parent/'QARC-NEXT-068'/'small.jsonl'
   count=ok=0
   for k,line in enumerate(src.open()):
    x=json.loads(line)
    if x.get('optional',n)!=n or x['a'][0].bit_count()!=2:continue
    E=[tuple(i for i in range(n) if a>>i&1) for a in x['a']]
    y=decide(n,E);assert ('q' in y)==(x['status']=='optimal-uniform')
    count+=1;ok+=int('q' in y)
    f.write(json.dumps(dict(n=n,line=k,**y))+'\n')
   print(n,count,ok,round(time.perf_counter()-t,4))

