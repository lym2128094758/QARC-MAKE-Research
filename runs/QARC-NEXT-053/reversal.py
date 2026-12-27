"""Audit all nested 2->4->8 transitions, using all-node intersection rather than selected endpoints."""
import sys,hashlib,json,csv
from pathlib import Path
W=Path(__file__).resolve().parent
sys.path.insert(0,str(W.parent/'QARC-NEXT-045'))
from engine import *
from scipy.special import expit
B=Path('E:/QARC-Research-Assets/QARC-044-055')
rows=collections.defaultdict(list)
for z in read(W/'sequential.gz'):rows[z['ds'],z['m']].append(z)
graphs=load(H/'graphs.json');results=[];allcnt=collections.Counter()
for (ds,m),rr in rows.items():
 ax,e=graphs['coco' if ds=='coco' else 'old601'];(a,c,h),_,_=paths(ax,e)
 z=np.load(B/ds/('score' if m=='vit' else 'rn50')/'matrix.npz')
 if ds=='coco':params=load(R/f'QARC-NEXT-007B/evidence/{m}-fit-parameters.json')
 elif m=='vit':
  fit=load(R/'QARC-NEXT-038/contrast.json');params=dict(center=fit['mu'],scale=fit['sigma'])
 else:params=load(R/'QARC-NEXT-006/evidence/rn50-parameters.json')['parameters']['standardized']
 sel=z['group']=='A';s=np.rint(expit((z['cos'][sel].astype(float)-params['center'])/params['scale'])*2**40).astype('int64')*25
 for obs,x,iid in zip(rr,s,z['ids'][sel],strict=True):
  assert obs['key']==hashlib.sha256(('NEXT050:'+ds+':'+iid).encode()).hexdigest()[:20]
  if not obs['D']:continue
  g=x[c]-x[a]-h*E
  for arm in ['0','1']:
   prev=None
   for i,k in enumerate([2,4,8]):
    q=obs['q'+arm][:k];Q=set(q)
    bad=[(int(a[j]),int(c[j]),int(g[j])) for j in np.flatnonzero(g>0) if g[j]>T*((a[j] not in Q)+(c[j] not in Q))]
    C=set.intersection(*({u,v} for u,v,t in bad)) if bad else set(range(len(ax)))
    K=bool(bad and not C&Q);assert K==obs['response'+arm][i][1]
    if prev:
     P,B0,C0,K0=prev
     assert set(B0)<=set(bad) and C<=C0
     assert (K0 and not K)==bool(K0 and C&(Q-P))
     allcnt['transitions']+=1
     if K0:allcnt['from_alert']+=1
     if K0 and not K:
      assert len(C0)==1 and all(d>T and len({u,v}&P)==1 for u,v,d in B0)
      free=next(iter(C0));lo=np.maximum(0,x-T);hi=np.minimum(S,x+T);lo[q]=hi[q]=x[q];lo[free]=0;hi[free]=S
      for u,v in reversed(e):lo[u]=max(lo[u],lo[v]-E)
      for u,v in e:hi[v]=min(hi[v],hi[u]+E)
      assert np.all(lo<=hi)
      results.append(dict(**obs,old=B0,new=bad,common=free,original=int(x[free]),interval=[int(lo[free]),int(hi[free])],scale=S,arm=arm,vector=x.tolist()))
    prev=Q,bad,C,K
names=[r['prompt_name'] for r in load(R/'QARC-NEXT-007B/evidence/graph.json')['nodes']]
dump(W/'reversals.json',dict(counts=allcnt,cases=results))
print(allcnt,len(results),len({r['key'] for r in results}))
for z in results:
 print(z['ds'],z['m'],z['key'],z['arm'],[(names[u],names[v],g/S) for u,v,g in z['old']],names[z['common']],z['original']/S,[j/S for j in z['interval']])
