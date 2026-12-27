"""Transfer evaluation to A0 IDs not in the earlier development cohort. No official test use."""
import sys,csv,time,json,hashlib,gzip,itertools,collections
from pathlib import Path
import numpy as np
from scipy.special import expit
H=Path(__file__).resolve().parent;R=H.parent;start=time.time()
for n in ['003','008','018','039']:sys.path.insert(0,str(R/f'QARC-NEXT-{n}'))
from inputs import graph,A,token,S
from calibrate import metrics
from withdrawal import evaluate_case
from diagnose import Scores,Graph
from repair import best_for_removed
def run():
 path=A/'QARC-032-042/clip-v2/scores.npz'
 assert hashlib.sha256(path.read_bytes()).hexdigest()=='10ca220929a1ca8bfa4aa0cbcbfd4b0e1d34d06c1b659a62dc8c80a1305b8eaa'
 fit=json.loads((R/'QARC-NEXT-038/contrast.json').read_bytes())
 ax,edges=graph('old601');g=Graph(ax,[(ax[i],ax[j]) for i,j in edges])
 old={x['ImageID'] for x in csv.DictReader((R/'QARC-NEXT-002/evidence/images.csv').open())}
 f=np.load(path);assert f['mids'].tolist()==ax
 mask=np.array([i not in old for i in f['ids']]);ids=f['ids'][mask]
 y=collections.defaultdict(dict)
 ann=A/'public-rebuild-v1/papers/validation-annotations-human-imagelabels-boxable.csv'
 assert hashlib.sha256(ann.read_bytes()).hexdigest()==json.loads((R/'QARC-NEXT-002/evidence/public-source.json').read_bytes())['metadata'][ann.name]['sha256']
 with ann.open() as file:
  for r in csv.DictReader(file):y[r['ImageID']][r['LabelName']]=int(r['Confidence'])
 p=expit((f['cos'][mask].astype(float)-fit['mu'])/fit['sigma']);s=np.rint(p*2**40).astype('int64')*25
 q=np.lexsort((np.broadcast_to(np.argsort(np.argsort(ax)),p.shape),-p),axis=1)[:,:4]
 d,k=metrics(s,q,edges);assert [len(ids),int(d.sum()),int(k.sum())]==fit['id-matched_nonshared']
 result=[];rec=[]
 for b in [0,1]:
  group=[]
  for i in np.flatnonzero(k):
   iid=str(ids[i]);query=q[i].tolist();state=Scores(g,s[i])
   r=evaluate_case(g,state,query,iid,'idmatched043',b);pol=r['policies']
   def action(x):return [int(v not in x['removed']) for v in query]
   lookup={tuple(sorted(w)):best_for_removed(state,query,w,S//5,b) for j in range(5) for w in itertools.combinations(query,j)}
   assert sum(a!=None for a in lookup.values())==r['independent']['feasible_withdrawal_subsets']
   uniform=[action(next(lookup[tuple(sorted(w[:j]))] for j in range(5) if lookup[tuple(sorted(w[:j]))]!=None)) for w in itertools.permutations(query)]
   methods={name:[action(pol[name])] for name in ['exact','lowest','violation']}
   methods.update(random50=list(map(action,pol['random'])),uniform24=uniform)
   v=dict(key=token('old',iid),q=query,b=b,labels=[y[iid].get(ax[j],-1) for j in query],methods=methods,verified=r['independent'])
   group.append(v);rec.append(v)
  ar={name:np.array([r['methods'][name] for r in group]) for name in methods}
  common=np.logical_and.reduce([ar[x].min(1)>0 for x in ['exact','lowest','violation','random50']])
  label=np.array([r['labels'] for r in group]);ps={n:a.mean(1) for n,a in ar.items()}
  ix=np.random.default_rng(43001).integers(len(group),size=(2000,len(group)))
  for m,prob in ps.items():
   for c in [.5,1,2]:
    v=ps['exact']-prob
    pair=np.stack([np.where(label<0,func(-v,c*v),np.where(label==1,-v,c*v)).mean(1) for func in [np.minimum,np.maximum]],axis=1)
    result.append(dict(delta=b,control=m,c=c,n=len(group),common=int(common.sum()),positive=int((label==1).sum()),negative=int((label==0).sum()),unknown=int((label<0).sum()),coverage=prob.mean(),withdraw=4*(1-prob.mean()),empty=(ar[m].sum(2)==0).mean(),lo=pair[:,0].mean(),hi=pair[:,1].mean(),endpoints=np.quantile(pair[ix].mean(1),[.025,.975],axis=0).tolist()))
 with gzip.GzipFile(str(H/'positions.jsonl.gz'),'wb',mtime=0) as f:
  for v in rec:f.write((json.dumps(v)+'\n').encode())
 with (H/'results.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,list(result[0]));w.writeheader();w.writerows(result)
 print('cohort D K contracts permutations elapsed',len(ids),d.sum(),k.sum(),len(rec),len(rec)*24,time.time()-start)
if __name__=='__main__':run()
