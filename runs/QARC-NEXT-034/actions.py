"""Fixed-position action evaluation. Historical internal replay, money costs in abstract units."""
from pathlib import Path
import itertools,sys,csv,gzip,json,time,collections,hashlib
import numpy as np
from scipy.special import expit
H=Path(__file__).resolve().parent;R=H.parent
for d in ['032','018']:sys.path.insert(0,str(R/('QARC-NEXT-'+d)))
from second import raw,rows,doc,csvrows
from inputs import A,S,EPS,graph,scores,token
P=A/'QARC-032-042/private'
def write(path,items):
 with path.open('w',encoding='utf8',newline='') as f:
  w=csv.DictWriter(f,list(items[0]));w.writeheader();w.writerows(items)
def data(ds,m):
 ax,edges=graph('old601' if ds=='old' else ds)
 if ds=='common':ids,s,_=scores(ds,m)
 else:
  p=doc(R/('QARC-NEXT-006/evidence/vit-parameters.json' if ds=='old' else 'QARC-NEXT-007B/evidence/vit-fit-parameters.json'))
  if ds=='old':p=p['parameters']['standardized']
  src=A/('public-rebuild-v1/predictions/vit-full/scores.npz' if ds=='old' else 'QARC-NEXT-007B/vit-analysis/scores.npz')
  assert hashlib.sha256(src.read_bytes()).hexdigest()==doc(R/'QARC-NEXT-008/protocol.json')['inputs_sha256'][ds+'_raw']
  with np.load(src) as f:
   ids=f['ids'].tolist();assert f['mids'].tolist()==ax
   s=np.rint(expit((f['cos'].astype(float)-p['center'])/p['scale'])*2**40).astype('int64')*25
 return dict(zip(ids,s)),edges
def evidence():
 refs={(v['dataset'],v['model'],v['delta'],v['u']):v for v in rows(R/'QARC-NEXT-014/evidence/per-contract.jsonl.gz')}
 tables={(ds,x['key'],x['b']):x for ds in ['old','coco'] for x in rows(R/f'QARC-LONG-002/F/{ds}-withdraw.jsonl.gz')}
 rec=collections.defaultdict(list)
 for (ds,m,b,u),q,row in raw():rec[ds,m].append((b,u,q,row))
 for (ds,m),values in sorted(rec.items()):
  store,edges=data(ds,m);n=len(values);ii=np.arange(n)
  x=np.stack([store[r['id']] for b,u,q,r in values]);a=np.array([q for b,u,q,r in values])
  feasible=np.zeros((n,16),bool)
  for mask in range(16):
   keep=[j for j in range(4) if not (mask>>j&1)]
   for free in [None]+keep:
    l=np.maximum(x-S//5,0);h=np.minimum(x+S//5,S)
    v=(ii[:,None],a[:,keep]);l[v]=h[v]=x[v]
    if free is not None:
     v=(ii,a[:,free]);l[v]=0;h[v]=S
    for i,j in reversed(edges):l[:,i]=np.maximum(l[:,i],l[:,j]-EPS)
    feasible[:,mask]|=(l<=h).all(1)&np.array([free is None or b==1 for b,u,q,r in values])
  for i,(b,u,q,row) in enumerate(values):
   ref=refs.pop((ds,m,b,u));qs=sorted(q);ms=np.flatnonzero(feasible[i]).tolist()
   if ds!='common':assert ms==tables.pop((ds,token(ds,row['id']),b))['feasible_masks']
   ret=[]
   for perm in itertools.permutations(q):
    for j in range(5):
     gone=perm[:j]
     if sum(1<<q.index(v) for v in gone) in ms:
      ret.append([int(v not in gone) for v in qs]);break
   assert len(ret)==24
   pol=row.get('policies',row.get('results'))
   z={};pred={}
   for name in ['exact','violation','lowest','random50']:
    policies=pol['random'] if name=='random50' else [pol[name]]
    z[name]=[[int(v not in r['removed']) for v in qs] for r in policies];pred[name]=[]
    for r in policies:
     assert sum(1<<q.index(v) for v in r['removed']) in ms
     mp=dict(zip(sorted(set(q)-set(r['removed'])),r['displayed'],strict=True))
     pred[name].append([mp.get(v,-1)/S for v in qs])
   assert max(map(sum,ret))==sum(z['exact'][0])
   z['uniform24']=ret
   yield dict(g=f'{ds}/{m}/{b}',u=u,q=qs,y=ref['labels'],s=(x[i,qs]/S).tolist(),ret=z,pred=pred)
 assert not refs and not tables
def div(a,b):return float(a/b) if b else None
def run():
 start=time.time();groups=collections.defaultdict(list)
 with gzip.GzipFile(str(H/'positions.jsonl.gz'),'wb',mtime=0) as f:
  for r in evidence():
   f.write((json.dumps(r,separators=(',',':'))+'\n').encode());groups[r['g']].append(r)
 actions=[];mc=[];paired=[];op=[]
 ext={(x['dataset'],x['u'],int(x['q'])):int(x['label']) for x in csvrows(P/'extended.csv') if x['label']}
 assert len(ext)==88
 for g,rr in sorted(groups.items()):
  n=len(rr);ds=g.split('/')[0]
  draws={m:np.array([r['ret'][m] for r in rr]) for m in rr[0]['ret']}
  p={m:a.mean(axis=1) for m,a in draws.items()}
  assert not np.logical_and.reduce([a.min(axis=1)>0 for a in draws.values()]).any()
  for seed in range(34001,34031):
   rng=np.random.default_rng(seed);orders=rng.integers(24,size=(n,500))
   d=draws['uniform24'][np.arange(n)[:,None],orders]
   for k in [1,5,10,25,50,100,500]:
    err=d[:,:k].mean(1)-p['uniform24']
    mc.append(dict(group=g,seed=seed,repeats=k,coverage_error=float(err.mean()),slot_mae=float(abs(err).mean())))
  for variant in ['historical','supplement88']:
   y=np.array([[ext.get((ds,r['u'],q),v) if variant!='historical' else v for q,v in zip(r['q'],r['y'])] for r in rr])
   for name,z in p.items():
    pos=y==1;neg=y==0;un=y<0
    info=dict(group=g,truth=variant,method=name,N=n,unknown=float(un.mean()),coverage=z.mean(),withdraw=4*(1-z.mean()),empty=(draws[name].sum(2)==0).mean(),pos_keep=div(z[pos].sum(),pos.sum()),neg_keep=div(z[neg].sum(),neg.sum()),pos_drop=div((1-z)[pos].sum(),pos.sum()),neg_drop=div((1-z)[neg].sum(),neg.sum()),risk_lo=div(z[neg].sum(),z.sum()),risk_hi=div(z[~pos].sum(),z.sum()),positive_drop_known=(1-z)[pos].sum()/y.size,negative_keep_known=z[neg].sum()/y.size,unknown_kept=div(z[un].sum(),z.sum()),score_pairs=None,brier_retained=None,at_half_errors=None)
    if name!='uniform24':
     score=np.array([r['pred'][name] for r in rr]);truth=np.broadcast_to(y[:,None,:],score.shape);known=(score>=0)&(truth>=0)
     assert np.array_equal(score>=0,draws[name].astype(bool))
     info.update(score_pairs=known.sum()/score.shape[1],brier_retained=div(((score[known]-truth[known])**2).sum(),known.sum()),at_half_errors=div(((score[known]>=.5)!=truth[known]).sum(),known.sum()))
    actions.append(info)
    if name=='exact':continue
    for c in [.5,1,2]:
     diff=p['exact']-z
     val=np.where(pos,-diff,c*diff)
     lo=np.where(un,np.minimum(-diff,c*diff),val);hi=np.where(un,np.maximum(-diff,c*diff),val)
     paired.append(dict(group=g,truth=variant,control=name,c=c,lower=lo.mean(),upper=hi.mean(),discordant_unknown=int(((diff!=0)&un).sum()),uniform_slot_mae=float(abs(z-p['uniform24']).mean())))
   for a,b in itertools.combinations(p,2):
    l,u=actions[-5+list(p).index(a)],actions[-5+list(p).index(b)]
    eq=abs(l['coverage']-u['coverage'])<1e-12
    risk=(l['risk_lo'] is not None and u['risk_lo'] is not None and l['risk_lo']==l['risk_hi']==u['risk_lo']==u['risk_hi'])
    valid=p[a].sum()>0 and p[b].sum()>0
    if valid:
     coef=p[a]/p[a].sum()-p[b]/p[b].sum()
     low=coef[neg].sum()+np.minimum(coef[un],0).sum();high=coef[neg].sum()+np.maximum(coef[un],0).sum()
     risk=abs(low)<1e-12 and abs(high)<1e-12
    op.append(dict(group=g,truth=variant,a=a,b=b,equal_coverage=eq,equal_point_risk=risk,delta_cov=l['coverage']-u['coverage'] if risk else None,delta_risk_lo=low if eq and valid else None,delta_risk_hi=high if eq and valid else None))
 for f,v in [('actions',actions),('risk',op),('paired',paired),('mc',mc)]:write(H/(f+'.csv'),v)
 print('cases',sum(map(len,groups.values())),'permutations',24*sum(map(len,groups.values())),'mc',len(mc),'coverage matched',sum(x['equal_coverage'] for x in op),'point risk matched',sum(x['equal_point_risk'] for x in op),'seconds',time.time()-start)
if __name__=='__main__':run()
