"""OOF diagnostics on explicit validation annotations. No use of official test."""
import numpy as np, hashlib,csv,sys,json,gzip,time,os
from pathlib import Path
from scipy.special import expit
from scipy.optimize import minimize,isotonic_regression
H=Path(__file__).resolve().parent;R=H.parent
sys.path.insert(0,str(R/'QARC-NEXT-018'))
from inputs import graph, A, S, EPS,token,local
def metrics(s,q,edges,tau=S//5,rev=False):
 n=len(q);ii=np.arange(n)
 def ok(free):
  l=np.maximum(s-tau,0);u=np.minimum(s+tau,S)
  if free is not None:
   v=(ii[:,None],q);l[v]=u[v]=s[v]
   v=(ii,q[:,free]);l[v]=0;u[v]=S
  if rev:
   for a,b in reversed(edges):l[:,a]=np.maximum(l[:,a],l[:,b]-EPS)
  else:
   for a,b in edges:u[:,b]=np.minimum(u[:,b],u[:,a]+EPS)
  return (l<=u).all(axis=1)
 d=ok(None)
 return d,d&~np.any([ok(i) for i in range(4)],axis=0)
def align(f,field,ids,mids):
 ax=[{v:j for j,v in enumerate(f[k].tolist())} for k in ('ids','mids')]
 return f[field][np.ix_(*[[a[x] for x in vs] for a,vs in zip(ax,(ids,mids))])]
def fit(x,y,z,method):
 if method=='iso':
  v,i,c=np.unique(x,return_inverse=True,return_counts=True)
  p=isotonic_regression(np.bincount(i,weights=y)/c,weights=c.astype(float))
  return np.interp(z,v,p.x),[len(p.blocks)-1,float(p.x.min()),float(p.x.max())],(v,p.x)
 if method=='z':
  mu=x.mean();sd=x.std()
  return expit((z-mu)/sd),[mu,sd],None
 if method in ('native','affine'):return (expit(z) if method=='native' else (1+z)/2),[],None
 def obj(w):
  t=x*w[0]+(w[1] if len(w)>1 else 0);err=expit(t)-y
  return np.mean(np.logaddexp(0,t)-t*y),np.array([np.mean(err*x),err.mean()][:len(w)])
 if method=='temp':
  from scipy.optimize import brentq
  grad=lambda a: np.mean(x*(expit(a*x)-y))
  high=1.
  while grad(high)<0 and high<1e8:high*=2
  slope=1e-8 if grad(1e-8)>=0 else brentq(grad,1e-8,high,xtol=1e-14)
  assert slope==1e-8 or abs(grad(slope))<1e-10
  return expit(z*slope),[slope],None
 pl=method=='platt'
 r=minimize(obj,[1.,0.] if pl else [1.],method='L-BFGS-B',jac=True,bounds=[(1e-8,None)]+([(None,None)] if pl else []),options={'ftol':1e-14,'gtol':1e-10})
 assert r.success,r
 return expit(z*r.x[0]+(r.x[1] if pl else 0)),r.x.tolist(),None
def run():
 npz=A/'public-rebuild-v1';summ=[];pars={};start=time.time();P=A/'QARC-032-042/cal';P.mkdir(exist_ok=True)
 with np.load(local('public-rebuild-v1/predictions/vit-full/scores.npz')) as v:
  ids=v['ids'].tolist();fold=v['fold_assignment']
  assert np.bincount(fold).tolist()==[600]*5
  for m,path in [('siglip','QARC-NEXT-003/siglip-full'),('oidv2','QARC-NEXT-010/resnet-old'),('vit','public-rebuild-v1/predictions/vit-full'),('rn50','public-rebuild-v1/predictions/rn50-full')]:
   ds='old601' if m=='rn50' else 'common';axis,edges=graph(ds)
   with np.load(npz/'labels.npz') as ann:
    assert hashlib.sha256((npz/'labels.npz').read_bytes()).hexdigest()==json.loads((R/'QARC-NEXT-002/evidence/verification.json').read_bytes())['local_artifacts']['labels.npz']['sha256']
    y=align(ann,'labels',ids,axis)
   fixed=align(v,'cos',ids,axis);q=np.lexsort((np.broadcast_to(np.argsort(np.argsort(axis)),fixed.shape),-fixed),axis=1)[:,:4]
   src=A/path/'scores.npz'
   if m!='rn50':assert src==local(path+'/scores.npz')
   else:assert hashlib.sha256(src.read_bytes()).hexdigest()==json.loads((R/'QARC-NEXT-002/evidence/verification.json').read_bytes())['local_artifacts'][path.replace('public-rebuild-v1/','')+'/scores.npz']['sha256']
   with np.load(src) as f:
    x=align(f,'logits',ids,axis).astype(float);co=align(f,'cos',ids,axis).astype(float) if 'cos' in f else None
   masks={};raw_stat=np.quantile(x,[.05,.5,.95]).tolist()
   for method in ['z','native','temp','platt','iso']+(['affine'] if co is not None else []):
    s=np.empty_like(x);params=[];curves={}
    for j in range(5):
     h=fold==j;tr=(~h)[:,None]&(y>=0);a=x[tr] if method!='z' else x[~h].ravel()
     s[h],w,curve=fit(a,y[tr],co[h] if method=='affine' else x[h],method)
     params.append([j,int(sum(y[tr]==1)),int(sum(y[tr]==0)),w])
     if curve is not None:curves[str(j)]=np.stack(curve)
    pars[m+'_'+method]=params
    if curves:np.savez_compressed(P/(m+'_iso.npz'),**curves)
    assert np.isfinite(s).all() and s.min()>=0 and s.max()<=1
    grid=np.rint(s*2**40).astype('int64')*25
    d,k=metrics(grid,q,edges);assert all(np.array_equal(t,u) for t,u in zip((d,k),metrics(grid,q,edges,rev=True)))
    if method=='z':
     d0,k0=d,k
     if ds=='common':assert (sum(d),sum(k))=={'vit':(2795,121),'siglip':(174,19),'oidv2':(2431,3)}.get(m)
    yy=y[y>=0];p=s[y>=0];bins=np.minimum((p*15).astype(int),14)
    resid=np.bincount(bins,weights=p-yy,minlength=15)
    c=d&d0
    row=dict(model=m,axis=len(axis),method=method,N=len(d),D=int(sum(d)),K=int(sum(k)),KD=float(k.sum()/d.sum()) if d.any() else None,KN=float(k.mean()),enter=int(sum(d&~d0)),exit=int(sum(d0&~d)),common=int(sum(c)),retain=int(sum(k&k0)),gain=int(sum(k&~k0)),lost=int(sum(k0&~k)),common_delta=int(sum(c&k)-sum(c&k0)),observed=len(yy),positive=int(yy.sum()),negative=int((yy==0).sum()),brier=float(np.mean((p-yy)**2)),ece=float(abs(resid).sum()/len(yy)),raw_q=raw_stat,prob_q=np.quantile(s,[.05,.5,.95]).tolist())
    summ.append(row);masks[method]=d.astype(int)+k.astype(int);print(m,method,row['D'],row['K'],row['brier'],flush=True)
   with gzip.GzipFile(str(H/(m+'.csv.gz')),'wb',mtime=0) as o:
    o.write(('key,'+','.join(masks)+'\n').encode())
    for i,id in enumerate(ids):o.write((token(ds,id)+','+','.join(str(z[i]) for z in masks.values())+'\n').encode())
 (H/'parameters.json').write_text(json.dumps(pars,indent=1),encoding='utf8')
 with (H/'summary.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(summ[0]));w.writeheader();w.writerows(summ)
 print('seconds',time.time()-start)
if __name__=='__main__':run()
