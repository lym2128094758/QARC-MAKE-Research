"""Supplementary action-only controls. Existing top-four audio alerts. No new labels, fit, event selection or embedding inference."""
from pathlib import Path
import numpy as np,itertools,collections,csv,hashlib,gzip,json,sys
from scipy.special import expit
H=Path(__file__).resolve().parent;R=H.parent
sys.path.insert(0,str(H));from actions import prefix,S,det,path,read,get,digest
from metrics import put
def solve(scores,axis,edges,query,tau,key,seq,ref=None):
 scores=list(map(int,scores));eps=S//10;t=round(tau*S);n=len(scores)
 def table(mask):
  remain={u for i,u in enumerate(query) if not mask>>i&1}
  for release in [None,*sorted(remain)]:
   lower=[max(0,v-t) for v in scores];upper=[min(S,v+t) for v in scores]
   for u in remain:lower[u]=upper[u]=scores[u]
   if release is not None:lower[release],upper[release]=0,S
   for _ in range(n):
    changes=False
    for a,b in edges:
     if upper[b]>upper[a]+eps:upper[b]=upper[a]+eps;changes=True
     if lower[a]<lower[b]-eps:lower[a]=lower[b]-eps;changes=True
    if not changes:break
   if any(a>b for a,b in zip(lower,upper)):continue
   diff=0 if release is None else max(0,lower[release]-scores[release],scores[release]-upper[release])
   yield (mask.bit_count(),int(diff>0),diff,sorted(axis[u] for u in set(query)-remain),axis[release] if diff else '')
 ok={m:v for m in range(16) if (v:=min(table(m),default=None)) is not None}
 assert 0 not in ok and 15 in ok
 exact=min(ok,key=ok.get);r=exact.bit_count()
 if ref:assert sorted(m for m in ok if m.bit_count()==r)==sorted(ref)
 inc=[0]*n
 for start in range(n):
  queue=[start];dist={start:0}
  for i in queue:
   for a,b in edges:
    if a==i and b not in dist:
     queue.append(b);dist[b]=dist[a]+1
     gap=scores[b]-scores[start]-eps*dist[b];inc[start]=max(inc[start],gap);inc[b]=max(inc[b],gap)
 stable=sorted(range(4),key=lambda i:axis[query[i]])
 low=prefix(sorted(stable,key=lambda i:scores[query[i]]),ok)
 vio=prefix(sorted(stable,key=lambda i:(-inc[query[i]],scores[query[i]])),ok)
 seed=int.from_bytes(hashlib.sha256(('060:20261226:'+seq+':'+key).encode()).digest()[:8],'big')
 gen=np.random.Generator(np.random.PCG64(seed));draws=[prefix(gen.permutation(stable).tolist(),ok) for _ in range(50)]
 orders=[prefix(i,ok) for i in itertools.permutations(stable)]
 def common(v):
  mask=15
  for m in v:mask&=~m
  return mask
 support=common([exact,low,vio])
 assert common(orders)==0
 return dict(domain=seq,key=key,tau=tau,exact=exact,lowest=low,violation=vio,deterministic=support,all53=support&common(draws),all24=common(orders),draws=' '.join(map(str,draws)),enum=' '.join(map(str,orders)))
def main():
 p=path(53,'audio');f=path(36,'axis.json');meta=get(f);allcases=[]
 fs=meta['mids'];edges=[(fs.index(x),fs.index(y)) for x,y in meta['edges']]
 z=np.load(f.parent/'logits.npz')
 for row in read(p/'space.jsonl.gz'):
  m=row['model']
  if not row.get('top_event',0):continue
  a,b=m.split('_');v=z[a].astype(float);x=v[100+row['row']]
  if b=='fit':x=(x-v[:100].mean())/v[:100].std()
  s=np.rint(expit(x)*2**40).astype(np.int64)*25
  q=np.argsort(-s,kind='stable')[:4].tolist();assert q==row['top4']
  allcases.append(dict(model=m,**solve(s,fs,edges,q,row['tau'],meta['eval_keys'][row['row']],'FSD')))
 recordings={r['fold']:r for r in json.load(gzip.open(p/'singapore.json.gz'))}
 for r in get(p/'casecheck.json')['cases']:
  u=recordings[r['fold']];axis=u['axis'];s=u['scores'][r['idx']]
  q=sorted(range(len(s)),key=lambda i:(-s[i],axis[i]))[:4];assert [axis[i] for i in q]==r['q']
  edges=[(axis.index(k.split('-')[0]),j) for j,k in enumerate(axis) if '-' in k]
  key=hashlib.sha256(('devicefold:%d:%d'%(r['fold'],r['idx'])).encode()).hexdigest()[:20]
  allcases.append(dict(model='ridge',**solve(s,axis,edges,q,r['tau']/100,key,'SINGA',r['optimal_masks'])))
 put('audio-masks.csv',allcases)
 src=[f,f.parent/'logits.npz',p/'space.jsonl.gz',p/'singapore.json.gz',p/'casecheck.json']
 put('audio-inputs.csv',[dict(path=x.relative_to(R).as_posix(),sha256=digest(x)) for x in src])
 for name in ['FSD','SINGA']:
  sel=[r for r in allcases if r['domain']==name]
  print(name,len(sel),len(set(r['key'] for r in sel)),sum(r['all53'].bit_count() for r in sel),sum(r['deterministic'].bit_count() for r in sel))
if __name__=='__main__':main()
