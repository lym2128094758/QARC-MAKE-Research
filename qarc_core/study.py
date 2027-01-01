"""Development fitting and locked paired evaluation; no image identity features."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import gzip,json,csv,sys,hashlib,time
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import binomtest,rankdata
from .engine import T,features,solve,graph,violations,baseline,family
ROOT=Path(__file__).resolve().parents[1]
def stage(i):return ROOT/'runs'/f'QARC-NEXT-{i:03}'
def write(p,z):p.write_bytes((json.dumps(z,indent=1,ensure_ascii=False,allow_nan=False)+'\n').encode())
def table(p,rows):
 with p.open('w',encoding='utf8',newline='') as f:
  w=csv.DictWriter(f,rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
def read(i):return json.load(gzip.open(stage(i)/'visual.json.gz'))
def data(z):
 for r in z['rows']:
  yield r['rank'],[v/(25*2**40) for v in r['s']],{int(i):v for i,v in r['known'].items()}
def fit(z):
 X=[];Y=[];fold=[]
 for i,s,y in data(z):
  f=features(s,z['edges'])
  for j,v in y.items():X.append(f[j]);Y.append(v);fold.append(i%5)
 X=np.array(X);Y=np.array(Y);fold=np.array(fold)
 def train(mask,k):
  x=X[mask,:k];y=Y[mask]
  def loss(w):
   t=x@w
   return np.logaddexp(0,t).sum()-y@t+.5*w@w,x.T@(expit(t)-y)+w
  r=minimize(loss,np.zeros(k),jac=True,method='L-BFGS-B',options={'ftol':1e-13})
  assert r.success
  return r.x.tolist()+[0.]*(X.shape[1]-k)
 models={}
 for k in [2,9]:
  pred=np.zeros(len(Y));co=[]
  for i in range(5):
   w=train(fold!=i,k);co.append(w);pred[fold==i]=expit(X[fold==i]@w)
  err=(Y!=(X[:,1]>=T));pe=np.where(X[:,1]>=T,1-pred,pred)
  auc=(rankdata(pe)[err].sum()-err.sum()*(err.sum()+1)/2)/(err.sum()*(~err).sum())
  models[str(k)]=dict(folds=co,coef=train(fold>=0,k),brier=float(np.mean((Y-pred)**2)),error_auc=float(auc))
 write(stage(105)/'fit.json',models);write(ROOT/'qarc_core/risk.json',{'coef':models['9']['coef'],'threshold':T,'source':'093 OI CLIP only'})
 return models
def metrics(x,y,d):
 tp=sum(v and x[j] for j,v in y.items());fp=sum(not v and x[j] for j,v in y.items());fn=sum(v and not x[j] for j,v in y.items())
 return dict(tp=int(tp),fp=int(fp),fn=int(fn),gain=sum(j in y and x[j]==y[j] for j in d),harm=sum(j in y and x[j]!=y[j] for j in d),deleted_true=sum(j in y and y[j] and not x[j] for j in d),unknown=sum(j not in y for j in d))
def run(z,dev=False,B=8,modes=None):
 models=fit(z) if dev else None
 rows=[];cases=[]
 for i,s,y in data(z):
  E=z['edges'];f=i%5
  for mode in modes or ['raw','onehop','up','down','pair','minimum','weighted','score_only','learned','selective']:
   if mode=='score_only' and not dev:continue
   r=solve(s,E,B,'selective' if mode=='score_only' else mode,models['2' if mode=='score_only' else '9']['folds'][f] if dev else None)
   d=r['changed'];post=[v>=T for v in r['scores']]
   assert len(d)<=B and (r['status']!='AUTO_REPAIR' or all(post[a]>=post[b] for a,b in E))
   m=metrics(post,y,d)
   rows.append(dict(rank=i,mode=mode,n=len(y),before=len(r['conflicts']),after=len(r['remaining']),edits=len(d),changes=' '.join(map(str,d)),status=r['status'],**m))
   if dev and mode=='selective':
    cases.append(dict(rank=i,source='OI validation 093',model='ViT-B/32',known=json.dumps(y),original=json.dumps(r['original']),conflicts=json.dumps(r['conflicts']),candidates=json.dumps(r['candidates']),changed=json.dumps(d),status=r['status'],**m))
 if dev:table(stage(104)/'cases.csv',cases)
 return rows
def summarize(rows):
 out=[];groups={};rng=np.random.default_rng(970120)
 for a in rows:groups.setdefault(a['mode'],[]).append(a)
 n=len(groups['raw']);idx=rng.integers(n,size=(10000,n))
 def net(g):return np.array([r['gain']-r['harm'] for r in g])
 for name,g in groups.items():
  assert [a['rank'] for a in g]==[a['rank'] for a in groups['raw']]
  def total(k):return sum(a[k] for a in g)
  u=net(g);unk=np.array([r['unknown'] for r in g]);tp,fp,fn=map(total,['tp','fp','fn'])
  it=dict(mode=name,N=n,evaluable=sum(r['n']>0 for r in g),cells=total('n'),conflict=sum(r['before']>0 for r in g),feasible=sum(r['before'] and r['status']=='AUTO_REPAIR' for r in g),modified=sum(r['edits']>0 for r in g),residual=sum(r['after']>0 for r in g),gain=total('gain'),harm=total('harm'),deleted_true=total('deleted_true'),unknown=total('unknown'),net=int(u.sum()),better=int(sum(u>0)),worse=int(sum(u<0)),tie=int(sum(u==0)),certain_better=int(sum(u>unk)),certain_worse=int(sum(u< -unk)),certain_tie=int(sum((u==0)&(unk==0))),indeterminate=int(sum((abs(u)<=unk)&(unk>0))),errors=fp+fn,microF1=2*tp/max(1,2*tp+fp+fn),precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn))
  for comp in ['raw','up']:
   delta=u-net(groups[comp]);l,h=np.quantile(delta[idx].mean(1),[.0125,.9875])
   it.update({comp+'_delta':float(delta.mean()),comp+'_lo':float(l),comp+'_hi':float(h),comp+'_sign_p':float(binomtest(int(sum(delta>0)),int(sum(delta!=0))).pvalue) if any(delta) else 1.})
  out.append(it)
 return out
if __name__=='__main__':
 dev=sys.argv[1]=='dev'
 if not dev:
  assert sys.argv[1]=='confirm'
  lock=json.loads((stage(116)/'lock.json').read_bytes())
  for p,h in lock['hashes'].items():assert hashlib.sha256((ROOT/p).read_bytes() if p.endswith('.gz') else (ROOT/p).read_bytes().replace(b'\r\n',b'\n')).hexdigest()==h
 target=stage(115 if dev else 117);start=time.monotonic()
 rows=run(read(93 if dev else 117),dev)
 table(target/'paired.csv',rows);out=summarize(rows);table(target/'summary.csv',out)
 for r in out:print(*(r[k] for k in ['mode','modified','gain','harm','net','better','worse','raw_lo','up_lo']))
 print('seconds',time.monotonic()-start)
