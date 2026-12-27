"""Staged experiments on real historic event vectors. No fresh training or outcome selection."""
import sys,math,random,time
from pathlib import Path
W=Path(__file__).resolve().parent
for n in ['045','046']:sys.path.insert(0,str(W.parent/('QARC-NEXT-'+n)))
from engine import *
from projection import solve as project
def main():
 start=time.time();src=R/'QARC-NEXT-045';graphs=load(src/'graphs.json')
 groups=collections.defaultdict(list);out=[]
 for x in read(src/'contracts.gz'):groups[x['axis'],x['model'],x['group']].append(x)
 def analyze(scores,ax,e,t,eps,q,b,detail=False):
  a,c,h=e;gaps=scores[c]-scores[a]-h*eps
  z=np.where(gaps>0)[0];p=[(int(a[i]),int(c[i]),int(gaps[i])) for i in z]
  F=project(q,p,t,b);r=F.r;upper=lower=0;unique=-1
  if r is not None:
   upper=math.comb(len(q),r);lower=1
   if upper<=128 and len(q)<=8:
    lower=upper=len(F.enumerate_small());unique=int(lower==1)
   elif r==0:unique=1
   elif b<=1 or detail:
    unique=int(not F.backbone()['U']);lower=2-unique
    if unique:upper=1
  return [int(max(gaps)<=2*t),r if r is not None else -1,lower,upper,unique]
 for (axis,model,group),rr in groups.items():
  ax,edges=graphs[axis];e,_,_=paths(ax,edges);by=collections.defaultdict(list)
  for row in rr:
   s=np.array(row['s']);q=row['q'];top=np.lexsort((np.argsort(np.argsort(ax)),-s)).tolist()
   def add(exp,k,b,t=20,u=10,seed=0,seq=None,sc=s,graph=e):
    query=top[:k] if seq is None else seq
    res=analyze(sc,ax,graph,t*S//100,u*S//100,query,b)
    by[exp,k,b,t,u,seed].append(res)
    out.append([row['key'],axis,model,group,exp,k,b,t,u,seed,*res])
   for k in [1,2,4,8,16,32]:
    for b in range(min(3,k)+1):
     if k>=16 and b>=2 and len(rr)>30 and row not in sorted(rr,key=lambda z:z['key'])[:30]:continue
     add('own',k,b)
   for t in [5,10,15,20,25,30,40]:
    for b in [0,1,2,3]:add('radius',4,b,t,seq=q)
   for eps in [0,5,15,20]:add('tolerance',4,1,u=eps,seq=q)
   for seed in range(51001,51031):
    gen=np.random.default_rng(int(hashlib.sha256((str(seed)+row['key']).encode()).hexdigest()[:16],16))
    add('random_query',4,1,seed=seed,seq=gen.choice(len(ax),4,False).tolist())
    noisy=np.clip(s+np.rint(gen.normal(0,.01,len(s))*S).astype('int64'),0,S)
    add('noise_fixed',4,1,seed=seed,seq=q,sc=noisy)
   for exp,sc in [('temperature2',np.sqrt(s/S)/(np.sqrt(s/S)+np.sqrt(1-s/S))),('shrink',.1+.8*s/S)]:
    add(exp,4,1,seq=q,sc=np.rint(sc*S).astype('int64'))
   j=max(range(len(edges)),key=lambda j:s[edges[j][1]]-s[edges[j][0]])
   u,v=edges[j];drop=edges[:j]+edges[j+1:]
   add('delete_max_edge',4,1,seq=q,graph=paths(ax,drop)[0])
   # Wrong parent with a strict topological predecessor. Keep DAG, recompute path closure.
   from graphlib import TopologicalSorter
   pred={i:[] for i in range(len(ax))}
   for a,c in edges:pred[c].append(a)
   order=list(TopologicalSorter(pred).static_order());wrong=next((a for a in order[:order.index(v)] if a not in pred[v]),None)
   if wrong is not None:
    edge=sorted(drop+[(wrong,v)],key=lambda x:order.index(x[1]));add('wrong_parent',4,1,seq=q,graph=paths(ax,edge)[0])
  print(axis,model,group,len(rr),len(out),time.time()-start,flush=True)
 gz(W/'sweep.gz',out);summary=collections.defaultdict(list)
 for k,*z in out:summary[tuple(z[:9])].append(z[9:])
 rows=[]
 for fields,v in summary.items():
  a=np.array(v);ok=a[:,1]>=0
  rows.append(dict(zip('axis model group experiment k b tau100 eps100 seed'.split(),fields))|dict(n=len(a),D=int(a[:,0].sum()),feasible=int(ok.sum()),mean_r=float(a[ok,1].mean()) if ok.any() else None,unique=int((a[:,4]==1).sum()),multiple=int((a[:,4]==0).sum()),unresolved=int((ok&(a[:,4]==-1)).sum()),max_lower=int(a[:,2].max()),max_upper=int(a[:,3].max())))
 write(W/'sweep.csv',rows);print(len(rows),len(out),time.time()-start)
if __name__=='__main__':main()
