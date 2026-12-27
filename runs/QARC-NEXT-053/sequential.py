"""Secondary protocol fdcc1a7. Decisions depend only on previously selected prefix and input scores."""
import sys,os,time,json,hashlib,gzip,collections
from pathlib import Path
W=Path(__file__).resolve().parent
sys.path.insert(0,str(W.parent/'QARC-NEXT-045'))
from engine import *
from scipy.special import expit
from scipy.stats import binomtest
B=Path(os.getenv('QARC_ASSETS','E:/QARC-Research-Assets'))/'QARC-044-055'
def select(s,top,ax,conf,rule):
 q=[];resp=[];Q=set()
 for stage in range(8):
  if rule and Q and not resp[-1][0]:
   candidates={v for v in top if v not in Q}
   p=collections.Counter()
   for a,c,g in conf:
    if a in Q and c in candidates:p[c]=max(p[c],g)
    if c in Q and a in candidates:p[a]=max(p[a],g)
   z=min(candidates,key=lambda v:(-p[v],-s[v],ax[v]))
  else:z=next(j for j in top if j not in Q)
  Q.add(z);q.append(z)
  failed=[Q&{a,c} for a,c,g in conf if g>T*((a not in Q)+(c not in Q))]
  resp.append([int(bool(failed)),int(bool(failed) and not set.intersection(*failed))])
 return q,resp
def audit(s,q,e):
 n=len(s);q=np.array(q);i=np.arange(n)
 lo=np.maximum(s-T,0);hi=np.minimum(s+T,S)
 for u,v in reversed(e):lo[:,u]=np.maximum(lo[:,u],lo[:,v]-E)
 d=(lo<=hi).all(1)
 # For every possible release, count obstructed lower bounds evaluated at all fixed points.
 # A lowered upper envelope can witness both a retained conflict and one with background.
 out=[]
 for k in [2,4,8]:
  t=q[:,:k];jj=(i[:,None],t)
  def ok(j):
   lo=np.maximum(s-T,0);hi=np.minimum(s+T,S);lo[jj]=hi[jj]=s[jj]
   if j>=0:lo[i,t[:,j]]=0;hi[i,t[:,j]]=S
   for u,v in e:hi[:,v]=np.minimum(hi[:,v],hi[:,u]+E)
   return np.all(lo<=hi,axis=1)
  no=ok(-1);repair=np.any([ok(j) for j in range(k)],axis=0)
  out.append([d&~no,d&~repair])
 return d,np.array(out).transpose(2,0,1)
def main():
 t=time.time();graphs=load(H/'graphs.json');rows=[];summary=[]
 primary={v['key']:int(v['K']) for v in csv.DictReader((R/'QARC-NEXT-050/flow.csv').open()) if v['group']=='A'}
 for ds,m in [('oi','vit'),('oi','rn50'),('coco','vit'),('coco','rn50')]:
  axis='coco' if ds=='coco' else 'old601';ax,e=graphs[axis];(a,c,h),_,_=paths(ax,e)
  p=B/ds/('score' if m=='vit' else 'rn50')/'matrix.npz';z=np.load(p);sel=z['group']=='A'
  assert sha(p)==(load(R/'QARC-NEXT-050/inputs.json')[ds]['matrix.npz'] if m=='vit' else load(R/'QARC-NEXT-051/rn-input.json')[ds])
  if ds=='coco':params=load(R/f'QARC-NEXT-007B/evidence/{m}-fit-parameters.json')
  elif m=='vit':
   fit=load(R/'QARC-NEXT-038/contrast.json');params=dict(center=fit['mu'],scale=fit['sigma'])
  else:params=load(R/'QARC-NEXT-006/evidence/rn50-parameters.json')['parameters']['standardized']
  s=np.rint(expit((z['cos'][sel].astype(float)-params['center'])/params['scale'])*2**40).astype('int64')*25
  top=np.lexsort((np.broadcast_to(np.argsort(np.argsort(ax)),s.shape),-s),axis=1)[:,:16]
  ids=z['ids'][sel];a_rows=[]
  for j in range(0,len(ids),512):
   batch=s[j:j+512];record=[]
   for u,x in enumerate(batch):
    key=hashlib.sha256(('NEXT050:'+ds+':'+ids[j+u]).encode()).hexdigest()[:20];g=x[c]-x[a]-h*E
    conf=[(int(a[i]),int(c[i]),int(g[i])) for i in np.flatnonzero(g>0)]
    d=int(g.max()<=2*T)
    r=dict(ds=ds,m=m,key=key,D=d)
    for rule in [0,1]:
     q,res=select(x,top[j+u].tolist(),ax,conf,rule)
     r['q'+str(rule)]=q;r['response'+str(rule)]=[[d*w for w in res[i]] for i in [1,3,7]]
    if m=='vit':assert r['response0'][1][1]==primary[key]
    record.append(r)
   for rule in [0,1]:
    d,v=audit(batch,[r['q'+str(rule)] for r in record],e)
    assert np.array_equal(d,[r['D'] for r in record]) and np.array_equal(v,[r['response'+str(rule)] for r in record])
   a_rows.extend(record)
  rows+=a_rows
  for j,k in enumerate([2,4,8]):
   for b in [0,1]:
    cnt=collections.Counter((x['response0'][j][b],x['response1'][j][b]) for x in a_rows if x['D'])
    w=cnt[0,1];l=cnt[1,0];over=sum(len(set(x['q0'][:k])&set(x['q1'][:k])) for x in a_rows)/len(a_rows)
    summary.append(dict(ds=ds,model=m,k=k,b=b,n=len(a_rows),D=sum(cnt.values()),top=cnt[1,1]+l,sequential=cnt[1,1]+w,both=cnt[1,1],only_top=l,only_seq=w,mean_overlap=over,reversed=sum(x['response1'][j-1][b]>x['response1'][j][b] for x in a_rows) if j else 0,p_raw=binomtest(w,l+w).pvalue if l+w else 1))
  print(ds,m,len(a_rows),time.time()-t,flush=True)
 gz(W/'sequential.gz',rows);write(W/'sequential.csv',summary)
if __name__=='__main__':main()
