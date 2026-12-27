"""Independent interval propagation and raw-edge epigraph LP. No generation imports or external assets."""
from pathlib import Path
import csv,itertools,json,gzip,sys,collections,time
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
H=Path(__file__).resolve().parent
def load(n):return json.load(gzip.open(H/(n+'.json.gz')))
def main(method):
 start=time.time();z=load('control');S=z['unit'];X=np.rint(np.load(H/'clean.npz')['scores'].astype(float)*S).astype('int64')
 E=z['edges'];n=X.shape[1];assert X.shape==(3000,601) and len(z['rows'])==3000
 degree=np.zeros(n,int);kids=[[] for i in range(n)]
 for u,v in E:degree[v]+=1;kids[u].append(v)
 order=list(np.flatnonzero(degree==0));edges=[]
 for u in order:
  for v in kids[u]:
   degree[v]-=1;edges.append((u,v))
   if not degree[v]:order.append(v)
 assert len(order)==n
 Q=np.array([v[0] for v in z['rows']]);I=np.arange(len(X))[:,None];eps=S//10
 reach=[set() for i in range(n)]
 for u,v in reversed(edges):reach[u]|=reach[v]|{v}
 assert all(len(set(q))==4 and not any(v in reach[u] for u,v in itertools.permutations(q,2)) for q in Q)
 def intervals(t,free):
  lo=(X-t).clip(0);hi=(X+t).clip(max=S);lo[I,free]=0;hi[I,free]=S
  for u,v in edges:hi[:,v]=np.minimum(hi[:,v],hi[:,u]+eps)
  for u,v in reversed(edges):lo[:,u]=np.maximum(lo[:,u],lo[:,v]-eps)
  ok=(lo<=hi).all(1)
  return ok,np.maximum(lo[I,free]-X[I,free],X[I,free]-hi[I,free]).clip(0)
 total=pos=wrong=0
 for j,pct in enumerate([15,20,30,50]):
  t=S*pct//100;ok,delta=intervals(t,Q);eligible=ok.copy()
  for l in range(4):
   good,v=intervals(t,Q[:,l:l+1]);eligible&=good
   assert np.all(v[good&ok,0]==delta[good&ok,l])
  for i,(_,bg,req,w,top) in enumerate(z['rows']):
   g,f,e,p,y=w[j];assert g==ok[i] and f==eligible[i]
   if g:assert e==delta[i].sum() and np.array_equal(delta[i],np.maximum(0,np.array(req)-t))
   if f:
    a=delta[i];assert y==(a.sum()-a.max()>S/1e6) and p==((a>S/1e9).sum()>=2);total+=1;pos+=y;wrong+=y!=p
 print('anti4',total,pos,wrong,flush=True)
 def valid(i,q,t,m,free):
  lo=(X[i]-t).clip(0);hi=(X[i]+t).clip(max=S)
  for l,v in enumerate(q):
   if not m>>l&1:lo[v]=hi[v]=X[i,v]
   elif free:lo[v]=0;hi[v]=S
  for u,v in edges:hi[v]=min(hi[v],hi[u]+eps)
  return (hi>=lo).all()
 events=load('m4');diff=[]
 assert len({(i,t) for i,t,*_ in events})==len(events)
 for i,t,q,anti,old,new in events:
  assert q==z['rows'][i][-1] and anti==(not any(v in reach[u] for u,v in itertools.permutations(q,2)))
  for f,w in enumerate((old,new)):
   a=[m for m in range(16) if valid(i,q,round(t*S),m,f)]
   assert w==[m for m in a if m.bit_count()==min(k.bit_count() for k in a)]
  if old!=new:diff.append((i,t,q,old,new))
 print('m4',len(events),'changes',len(diff),diff[:1],flush=True)
 maxerr=maxres=maxgap=drift=0;lower=1;over=[]
 for r in load('l1'):
  i=r['image_index'];q=z['rows'][i][-1];x=X[i]/S;t=r['tau'];ii=[];jj=[];vv=[];b=[]
  def add(rhs,*pairs):
   for j,val in pairs:ii.append(len(b));jj.append(j);vv.append(val)
   b.append(rhs)
  for a,c in E:add(.1,(a,-1),(c,1))
  for k,v in enumerate(q):add(x[v],(v,1),(n+k,-1));add(-x[v],(v,-1),(n+k,-1))
  mat=coo_matrix((vv,(ii,jj)),shape=(len(b),n+4)).tocsr()
  box=[(0.,1.) if j in q else (max(0.,s-t),min(1.,s+t)) for j,s in enumerate(x)]+[(0,1)]*4
  ret=linprog([0]*n+[1]*4,A_ub=mat,b_ub=b,bounds=box,method=method)
  assert ret.success and ret.fun>.15
  stored=X[i].astype(float)/S
  lo32=(stored.astype('float32')-t).astype(float);hi32=(stored.astype('float32')+t).astype(float)
  legacybox=[(0.,1.) if j in q else (max(0.,lo32[j]),min(1.,hi32[j])) for j in range(n)]+[(0,1)]*4
  old=linprog([0]*n+[1]*4,A_ub=mat,b_ub=b,bounds=legacybox,method=method)
  assert old.success
  maxerr=max(maxerr,abs(old.fun-r['e_Q']))
  drift=max(drift,abs(ret.fun-r['e_Q']))
  if abs(ret.fun-r['e_Q'])>=1e-7:over.append((i,t))
  # Verify historical multipliers in integer units using the *old* variable order.
  t0=round(t*S);xx=X[i];support=dict(r['support']);coef=collections.Counter();rhs=idx=0
  def use(h,*pairs):
   nonlocal idx,rhs
   m=support.get(idx,0);idx+=1
   assert m>=0 and int(m)==m
   if m:
    rhs+=int(m)*int(h)
    for j,w in pairs:coef[j]+=int(m)*w
  for a,c in E:use(eps,(c,1),(a,-1))
  for v in range(n):
   if v not in q:use(xx[v]+t0,(v,1));use(-xx[v]+t0,(v,-1))
  for v in set(q):
   use(xx[v],(v,1),(n+v,-1));use(-xx[v],(v,-1),(2*n+v,-1));coef[n+v]+=1;coef[2*n+v]+=1
  for v in range(n):use(S,(v,1));use(0,(v,-1))
  for v in range(n):use(0,(n+v,-1));use(0,(2*n+v,-1))
  assert len(support)==len(r['support']) and not any(coef.values()) and max(support)<idx and -rhs>3*S//20
  lower=min(lower,-rhs/S);maxgap=max(maxgap,abs(ret.fun+rhs/S));maxres=max(maxres,float((mat@ret.x-b).max()))
  for j,v in enumerate(q):
   lo=(xx-t0).clip(0);hi=(xx+t0).clip(max=S);lo[v]=0;hi[v]=S
   for u,c in edges:hi[c]=min(hi[c],hi[u]+eps)
   for u,c in reversed(edges):lo[u]=max(lo[u],lo[c]-eps)
   d=max(0,lo[v]-xx[v],xx[v]-hi[v]);assert (lo<=hi).all() and d<=3*S//20
   flo=lo32.clip(0);fhi=hi32.clip(max=1);flo[v]=0;fhi[v]=1
   for u,c in edges:fhi[c]=min(fhi[c],fhi[u]+.1)
   for u,c in reversed(edges):flo[u]=max(flo[u],flo[c]-.1)
   approx=max(0,flo[v]-x[v],x[v]-fhi[v])
   maxerr=max(maxerr,abs(approx-r['singles'][j]))
   drift=max(drift,abs(float(d)/S-r['singles'][j]))
 print('legacy recompute, exact gap, residual, input drift, over threshold',maxerr,maxgap,maxres,drift,over)
 assert max(maxerr,maxgap,maxres)<1e-7
 print('l1',len(load('l1')),method,'lower',lower,'maxerr',maxerr,'gap',maxgap,'primal residual',maxres,'seconds',round(time.time()-start,3))
if __name__=='__main__':
 if not __debug__:raise RuntimeError()
 main(sys.argv[1] if len(sys.argv)>1 else 'highs-ipm')
