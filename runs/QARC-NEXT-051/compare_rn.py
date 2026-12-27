"""Paired RN50 check. Event selection uses scores only. No pooling across query families."""
import sys,collections,time
from pathlib import Path
W=Path(__file__).resolve().parent
for n in ['045','050']:sys.path.insert(0,str(W.parent/('QARC-NEXT-'+n)))
from engine import *
from acquire import A,B,P
from scipy.special import expit
from scipy.stats import binomtest
def run():
 start=time.time();ref={r['key']:r for r in csv.DictReader((R/'QARC-NEXT-050/flow.csv').open())};graphs=load(H/'graphs.json');params=load(R/'QARC-NEXT-038/contrast.json')
 labels=collections.defaultdict(dict)
 for r in csv.DictReader((P/'papers/validation-annotations-human-imagelabels-boxable.csv').open()):labels[r['ImageID']][r['LabelName']]=int(r['Confidence'])
 truth=load(B/'coco-labels.json');pair=[];cases=[];inputs={}
 for ds,axis in [('oi','old601'),('coco','coco')]:
  ax,e=graphs[axis];path,_,_=paths(ax,e);a,c,h=path
  root=B/ds;v=np.load(root/'score/matrix.npz');z=np.load(root/'rn50/matrix.npz')
  assert v['ids'].tolist()==z['ids'].tolist() and v['axis'].tolist()==z['axis'].tolist()==ax
  inputs[ds]=sha(root/'rn50/matrix.npz')
  vr=load(R/'QARC-NEXT-007B/evidence/vit-fit-parameters.json') if ds=='coco' else dict(center=params['mu'],scale=params['sigma'])
  rr=load(R/'QARC-NEXT-007B/evidence/rn50-fit-parameters.json') if ds=='coco' else load(R/'QARC-NEXT-006/evidence/rn50-parameters.json')['parameters']['standardized']
  def cal(x,p):return np.rint(expit((x['cos'].astype(float)-p['center'])/p['scale'])*2**40).astype('int64')*25
  vs=cal(v,vr);rs=cal(z,rr)
  def query(s):return np.lexsort((np.broadcast_to(np.argsort(np.argsort(ax)),s.shape),-s),axis=1)[:,:4]
  for family,queries in [('own',query(rs)),('fixed',query(vs))]:
   for i,iid in enumerate(z['ids']):
    key=hashlib.sha256(('NEXT050:'+ds+':'+iid).encode()).hexdigest()[:20]
    group=ref[key]['group'];q=queries[i].tolist();s=rs[i];diff=s[c]-s[a]-h*E;D=int(diff.max()<=2*T);K=0
    if D:
     # feasibility with one free query by hitting every violated fixed pair
     constraints=[];Q=set(q)
     for j in np.flatnonzero(diff>0):
      u,w=int(a[j]),int(c[j]);ends=Q&{u,w}
      if diff[j]>(2-len(ends))*T:constraints.append(ends)
     K=int(bool(constraints) and not set.intersection(*constraints))
    pair.append([ds,group,key,family,int(ref[key]['D']),int(ref[key]['K']),D,K])
    if not K:continue
    inc,tab=solve(s,q,ax,e,path)
    p=pick(s,q,ax,inc,tab,1);assert p['r']>0
    total=vs[i,q]+s[q]
    def tie(m):
     j,val=p['edits'][str(m)]
     return (sum(int(total[o]) for o in bits(m)),int(j>=0),abs(int(s[q[j]])-val) if j>=0 else 0,sorted(ax[q[o]] for o in bits(m)))
    p['act']['mean2']=min(p['opt'],key=tie)
    y=[labels[iid].get(ax[j],-1) if ds=='oi' else 1 if ax[j].startswith('leaf:') and int(ax[j][5:]) in truth[iid] else -1 for j in q]
    cases.append(dict(ds=ds,group=group,key=key,family=family,q=q,y=y,vit=vs[i,q].tolist(),scores=s.tolist(),**p))
 gz(W/'rn-events.gz',cases);gz(W/'rn-flow.gz',pair);dump(W/'rn-input.json',inputs)
 summary=[];results=[]
 for ds,g,family in itertools.product(['oi','coco'],['pilot','A','B'],['own','fixed']):
  sub=[r for r in pair if (r[0],r[1],r[3])==(ds,g,family)]
  common=[r for r in sub if r[4] and r[6]];counts=collections.Counter((r[5],r[7]) for r in common)
  u,w=counts[1,0],counts[0,1]
  summary.append(dict(ds=ds,group=g,family=family,n=len(sub),viD=sum(r[4] for r in sub),rnD=sum(r[6] for r in sub),viK=sum(r[5] for r in sub),rnK=sum(r[7] for r in sub),bothD=len(common),viOnly=u,rnOnly=w,bothK=counts[1,1],p=binomtest(u,u+w).pvalue if u+w else None))
  if g=='A':print(summary[-1])
  rows=[x for x in cases if (x['ds'],x['group'],x['family'])==(ds,g,family)]
  if not rows:continue
  for m in rows[0]['act']:
   lo=[];hi=[];count=0
   for x in rows:
    a=x['act'][m];b=x['act']['exact'];count+=a!=b
    d=[((a^z).bit_count()-(b^z).bit_count())/4 for z in range(16) if all(t<0 or t==1-(z>>j&1) for j,t in enumerate(x['y']))];lo.append(min(d));hi.append(max(d))
   results.append(dict(ds=ds,group=g,family=family,method=m,n=len(rows),changed=count,lower=np.mean(lo),upper=np.mean(hi),wins=sum(v<0 for v in hi),losses=sum(v>0 for v in lo)))
 write(W/'rn-summary.csv',summary);write(W/'rn-bounds.csv',results);print('image-query evaluations',len(pair),'K',len(cases),'seconds',time.time()-start)
if __name__=='__main__':run()
