"""Run after predict.py. V4 direct +/- and positive-only COCO. Inputs stay private."""
import sys,os,time,csv,json,numpy as np,hashlib,collections
from pathlib import Path
D=Path(__file__).resolve().parent;R=D.parent
for i in ['045','050']:sys.path.insert(0,str(R/('QARC-NEXT-'+i)))
from engine import *
from acquire import A,B,P,C
from scipy.special import expit
from summarize import summarize
def run():
 graphs=load(R/'QARC-NEXT-045/graphs.json');dump(D/'graphs.json',graphs)
 p=load(R/'QARC-NEXT-038/contrast.json');p2=load(R/'QARC-NEXT-007B/evidence/vit-fit-parameters.json')
 yy=collections.defaultdict(dict)
 for r in csv.DictReader((P/'papers/validation-annotations-human-imagelabels-boxable.csv').open()):yy[r['ImageID']][r['LabelName']]=int(r['Confidence'])
 cy=load(B/'coco-labels.json');events=[];flow=[];ledger=[];inputs={}
 for ds,axis,mu,sd in [('oi','old601',p['mu'],p['sigma']),('coco','coco',p2['center'],p2['scale'])]:
  ax,edges=graphs[axis];(a,c,h),parents,depth=paths(ax,edges)
  root=B/ds;src=root/'score/matrix.npz'
  inputs[ds]={f.name:sha(f) for f in [root/'plan.json',root/'ledger.json',src]}
  z=np.load(src);ids=z['ids'].tolist();assert ax==z['axis'].tolist()
  plan=load(root/'plan.json');keep=[x['id'] for x in plan if False]
  for g,i,reason,source,n,err,digest in load(root/'ledger.json'):
   k=hashlib.sha256(('NEXT050:'+ds+':'+plan[i]['id']).encode()).hexdigest()[:20]
   ledger.append(dict(ds=ds,group=g,rank=i,key=k,state=reason,source=source,n=n,errors=err,sha256=digest))
   if reason=='admit':keep.append(plan[i]['id'])
  assert keep==ids
  for j in range(0,len(ids),256):
   x=z['cos'][j:j+256].astype(float);s=np.rint(expit((x-mu)/sd)*2**40).astype(np.int64)*25
   q=np.lexsort((np.broadcast_to(np.argsort(np.argsort(ax)),s.shape),-s),axis=1)[:,:4]
   mx=(s[:,c]-s[:,a]-h*E).max(1);n=len(s);ix=np.arange(n)
   def allowed(f):
    lo=np.maximum(0,s-T);hi=np.minimum(S,s+T)
    if f>=0:
     v=(ix[:,None],q);lo[v]=hi[v]=s[v];v=(ix,q[:,f]);lo[v]=0;hi[v]=S
    for u,v in edges:hi[:,v]=np.minimum(hi[:,v],hi[:,u]+E)
    return np.all(lo<=hi,axis=1)
   d=allowed(-1);assert np.array_equal(d,mx<=2*T)
   alarm=d&~np.any([allowed(f) for f in range(4)],axis=0)
   for l,iid in enumerate(ids[j:j+n]):
    group=str(z['group'][j+l]);key=hashlib.sha256(('NEXT050:'+ds+':'+iid).encode()).hexdigest()[:20]
    query=q[l].tolist();multi=any(len(parents[u])>1 for u in query)
    take=False;num=0
    if alarm[l]:
     inc,tab=by_paths(s[l],query,(a,c,h));num=len(pick(s[l],query,ax,inc,tab,1)['opt'])
     take=group!='B' or num>1 or multi or mx[l]>=3*S//10
     if take:
      labels=[yy[iid].get(ax[u],-1) if ds=='oi' else 1 if ax[u].startswith('leaf:') and int(ax[u][5:]) in cy[iid] else -1 for u in query]
      events.append(dict(key=key,group=group,model='vit',axis=axis,q=query,s=s[l].tolist(),y=labels))
    flow.append(dict(ds=ds,group=group,key=key,D=int(d[l]),K=int(alarm[l]),multi=int(multi),maxgap=int(mx[l]),sets=num,take=int(take)))
 gz(D/'contracts.gz',events);write(D/'flow.csv',flow);write(D/'acquisition.csv',ledger);dump(D/'inputs.json',inputs)
 print('rows',len(flow),'admission',collections.Counter((v['ds'],v['group'],v['state']) for v in ledger))
 print('D,K,take',[(ds,g,*[sum(r[m] for r in flow if r['ds']==ds and r['group']==g) for m in ('D','K','take')]) for ds in ('oi','coco') for g in ('pilot','A','B')])
 study(D,D);summarize(D)
if __name__=='__main__':run()
