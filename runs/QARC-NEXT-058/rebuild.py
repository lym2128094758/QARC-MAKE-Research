"""Integer path replay of v1 and corrected permissions. Only the 3,000 validation IDs."""
import sys,os,hashlib,json,gzip,itertools,collections,csv,time
from pathlib import Path
import numpy as np
from scipy.sparse.csgraph import shortest_path
from scipy.stats import binomtest
H=Path(__file__).resolve().parent;A=Path(os.getenv('QARC_ASSETS','E:/QARC-Research-Assets'));B=A/'QARC-056-065';W=B/'same-id';P=A/'QARC-032-042';S=20*(1<<40);E=S//10
def load(f):return json.loads(f.read_bytes())
def sha(b):return hashlib.sha256(b).hexdigest()
def write(p,r):
 with (H/p).open('w',newline='',encoding='utf8') as f:
  w=csv.DictWriter(f,fieldnames=list(r[0]));w.writeheader();w.writerows(r)
def dump(p,x):(H/p).write_text(json.dumps(x,indent=1),encoding='utf8')
def gz(p,x):
 with gzip.GzipFile(str(H/p),'wb',mtime=0) as f:f.write(json.dumps(x,separators=(',',':')).encode())
def graph():
 z=np.load(W/'scores601_crossfit_1000.npz');axis=z['mids'].tolist();ids=z['ids'].tolist();assert ids==sorted(set(ids)) and len(ids)==3000
 edges=set()
 def walk(n):
  for ch in n.get('Subcategory',[]):
   if n['LabelName'] in axis and ch['LabelName'] in axis:edges.add((axis.index(n['LabelName']),axis.index(ch['LabelName'])))
   walk(ch)
 walk(load(P/'A0/papers/bbox_labels_600_hierarchy.json'))
 G=np.zeros((len(axis),len(axis)),int)
 for i,j in edges:G[i,j]=1
 D=shortest_path(G,directed=True,unweighted=True);a,b=np.where((D>0)&np.isfinite(D))
 return ids,axis,sorted(edges),D,a,b,D[a,b].astype('int64')*E
def bundles(D):
 n=len(D);q=[None]*3000
 def extend(r,x,w=-1):
  while len(x)<4:
   v=int(r.integers(n))
   if v!=w and all(not np.isfinite(D[v,j]) and not np.isfinite(D[j,v]) for j in x):x.append(v)
  return x
 for j in range(8):
  r=np.random.default_rng(1000+j)
  for i in range(j,3000,8):
   q[i]=extend(r,[])
   for _ in range(120):
    w=int(r.integers(n));desc=np.flatnonzero(np.isfinite(D[w])&(D[w]>0))
    if len(desc)<2:continue
    a,b=map(int,r.choice(desc,2,replace=False))
    if not np.isfinite(D[a,b]) and not np.isfinite(D[b,a]):extend(r,[a,b],w);break
   else:extend(r,[])
 return q
def control():
 ids,axis,edges,D,a,b,d=graph()
 z=np.load(W/'scores601_crossfit_1000.npz');x=z['scores'].astype(float);X=np.rint(x*S).astype('int64');assert np.array_equal(X/S,x)
 queries=bundles(D);out=[];tot=[]
 for i,Q in enumerate(queries):
  assert len(set(Q))==4 and all(not np.isfinite(D[u,v]) for u,v in itertools.permutations(Q,2))
  g=X[i,b]-X[i,a]-d
  own=np.isin(a,Q)|np.isin(b,Q);bg=int(g[~own].max(initial=0))
  req=[int(g[(a==u)|(b==u)].max(initial=0)) for u in Q]
  top=np.argsort(-x[i])[:4].tolist()
  witness=[]
  for pct in [15,20,30,50]:
   t=pct*S//100
   group=bg<=2*t;allfinite=group and max(req)<=2*t
   ds=[max(0,k-t) for k in req]
   witness.append([int(group),int(allfinite),sum(ds) if group else None,int(sum(k>1e-9*S for k in ds)>=2) if allfinite else None,int(sum(ds)-max(ds)>1e-6*S) if allfinite else None])
  out.append([Q,bg,req,witness,top])
 for j in range(4):
  f=[z[3][j] for z in out];tot.append([sum(v[0] for v in f),sum(v[1] for v in f),sum(v[4] or 0 for v in f),sum(v[3]!=v[4] for v in f)])
 print('control (joint,all,positive,mismatch)',tot,flush=True)
 gz('control.json.gz',dict(unit=S,edges=edges,axis=axis,rows=out));np.savez_compressed(H/'clean.npz',scores=z['scores'])
 dump('control-summary.json',dict(n=len(out),unique=len(set((i,tuple(sorted(z[0]))) for i,z in enumerate(out))),cells=tot))
def flags(z,Q,a,b,d,pct):
 x=np.rint(z.astype(float)*S).astype('int64');t=S*pct//100
 # v1 releases are returned to the background box. v2 releases remove that endpoint restriction.
 den=[];old=[];new=[];maxg=[]
 for j in range(0,len(z),120):
  X=x[j:j+120];q=Q[j:j+120];g=X[:,b]-X[:,a]-d;D=g.max(1)<=2*t
  ca=np.zeros_like(g,dtype=bool);cb=ca.copy()
  for v in q.T:ca|=v[:,None]==a;cb|=v[:,None]==b
  bound=(~ca)*t+(~cb)*t
  ok=np.zeros(len(X),bool);ok2=ok.copy()
  for v in q.T:
   touch=(v[:,None]==a)|(v[:,None]==b)
   ok|=(g<=bound+t*touch).all(1);ok2|=((g<=bound)|touch).all(1)
  den.extend(D.tolist());old.extend((D&~ok).tolist());new.extend((D&~ok2).tolist());maxg.extend(g.max(1).tolist())
 return np.array(den),np.array(old),np.array(new),maxg
def conditions():
 ids,axis,edges,D,a,b,d=graph()
 levels={}
 for f,field in [('scores601_crossfit_1000.npz','ViT'),('scores601_rn50_crossfit_1020.npz','RN50'),('m6_jpeg_crossfit.npz','qfs'),('m6_noise_blur_crossfit.npz','conds')]:
  with np.load(W/f) as z:
   assert z['ids'].tolist()==ids and z['mids'].tolist()==axis
   if field in z:levels.update({str(k):x for k,x in zip(z[field],z['scores'])})
   else:levels[field]=z['scores']
 table=[];data={};t0=time.time()
 for c,x in levels.items():
  q=np.argsort(-x,axis=1)[:,:4]
  if c=='ViT':fixed=q
  for fam,Q in [('own',q),('fixed',fixed)]:
   for pct in [15,20,30]:
    den,h,h2,m=flags(x,Q,a,b,d,pct);key=c+'_'+fam+'_'+str(pct)
    data[key]=np.packbits(np.stack([den,h,h2]),axis=1)
    table.append(dict(level=c,family=fam,tau=pct,N=len(x),D=int(den.sum()),K=int(h.sum()),corrected=int(h2.sum()),changed=int((h!=h2).sum()),unchanged=int(np.all(np.sort(q)==np.sort(fixed),axis=1).sum())))
  print(c,table[-6]['D'],table[-6]['K'],round(time.time()-t0,2),flush=True)
 write('conditions.csv',table);np.savez_compressed(H/'flags.npz',**data)
def m4():
 ids,axis,e,D,a,b,d=graph();x=np.load(W/'scores601_crossfit_1000.npz')['scores'].astype(float)
 old=load(W/'m4_m5_l0_results.json')['events'];anti=set();cnt=collections.Counter();out=[]
 for row in old:
  i=row['image_index'];Q=row['Q'];assert ids[i]==row['image_id'] and np.argsort(-x[i])[:4].tolist()==Q
  t=round(row['tau']*S);s=np.rint(x[i]*S).astype('int64')
  g=s[b]-s[a]-d;isanti=all(not np.isfinite(D[u,v]) for u,v in itertools.permutations(Q,2))
  assert isanti==row['category'].startswith('anti')
  if isanti:anti.add(i)
  cand=[]
  for mode in ('box','free'):
   masks=[]
   for m in range(16):
    fix=[v for j,v in enumerate(Q) if not m>>j&1];free=set(Q)-set(fix);w=np.full(len(s),t,dtype=np.int64);w[fix]=0
    if mode=='free':w[list(free)]=S
    if (g<=w[a]+w[b]).all():masks.append(m)
   k=min(m.bit_count() for m in masks)
   cand.append([m for m in masks if m.bit_count()==k])
  assert set(cand[0])=={sum(1<<Q.index(j) for j in r) for r in row['l0_min_change_sets']}
  cnt[isanti,cand[0][0].bit_count(),cand[1][0].bit_count()]+=1
  out.append([i,row['tau'],Q,isanti,*cand])
 assert len(set((z[0],z[1]) for z in out))==len(out)
 gz('m4.json.gz',out);print('m4 events,unique,anti,unique anti',len(out),len(set(z[0] for z in out)),sum(z[3] for z in out),len(anti),cnt)
 events=load(W/'m4_l1_certificates.json')
 for z in events:z.pop('image_id');z.pop('Q_names')
 gz('l1.json.gz',events)
 for n in ['m5_eval_results','m6_extended_results','step0_confirm_results']:
  if (W/(n+'.json')).is_file():dump(n+'.json',load(W/(n+'.json')))
if __name__=='__main__':
 for n in sys.argv[1:]:globals()[n]()
