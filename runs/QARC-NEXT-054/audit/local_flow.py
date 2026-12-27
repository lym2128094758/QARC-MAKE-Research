"""Optional local cohort audit. Reads validation/train only. Refuses raw ID export.
No evaluation images, original votes, pre-trained weights or QARC-NEXT-007 inputs.
"""
import os,time,collections as C,hashlib,sys,json,gzip,csv,zipfile
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from scipy.special import expit
H=Path(__file__).resolve().parent;R=H.parents[1];D=R/'QARC-NEXT-050'
A=Path(os.environ.get('QARC_ASSETS','E:/QARC-Research-Assets'));L=A/'QARC-044-055';B=A/'public-rebuild-v1'
S=25*2**40;T=S//5;E=S//10
def obj(p):return json.loads(p.read_bytes())
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rows(p):
 with p.open(encoding='utf-8-sig',newline='') as f:yield from csv.DictReader(f)
def digest(s):return hashlib.sha256(s.encode()).hexdigest()
def key(d,i):return digest('NEXT050:'+d+':'+i)[:20]
def sample():
 meta=B/'papers/validation-images-with-rotation.full.csv'
 prior=set()
 for p in [B/'predictions/vit-full',A/'QARC-032-042/clip-v2',A/'QARC-NEXT-006/vit-full']:
  with np.load(p/'scores.npz') as z:prior.update(z['ids'].tolist())
 eligible={r['ImageID'] for r in rows(meta) if r['License'].split('://')[-1].strip('/')=='creativecommons.org/licenses/by/2.0'}-prior
 wanted=set();coco_source=A/'QARC-NEXT-007B/source/annotations_trainval2017.zip'
 sys.path.insert(0,str(A/'QARC-032-042/private/dep'))
 import ijson
 with zipfile.ZipFile(coco_source) as f:
  with f.open('annotations/instances_train2017.json') as a:
   it=ijson.items(a,'images.item')
   for r in it:
    if r['license'] in (4,5):wanted.add(str(r['id']))
 plans={}
 for ds,x,n in [('oi',eligible,13128),('coco',wanted,1532)]:
  plans[ds]=obj(L/ds/'plan.json')
  assert len(x)>=n and len(plans[ds])==n
  assert [v['id'] for v in plans[ds]]==sorted(x,key=lambda i:digest('044-055-v1:'+ds+':'+i))[:n]
  for i,v in enumerate(plans[ds]):
   p,a=(128,10000) if ds=='oi' else (32,1000)
   assert v['i']==i and v['g']==('pilot' if i<p else ('A' if i<p+a else 'B'))
 return plans,{'oi_eligible':len(eligible),'coco_eligible':len(wanted),'not_in_OI_prior_ids':len(prior),'oi_source':sha(meta),'coco_source':sha(coco_source)}
def run():
 start=time.perf_counter();plans,info=sample();print('PASS independent cohort IDs',info,flush=True)
 if '--plan' in sys.argv:return
 # Independently screen the 64-bit difference hashes in 8-byte chunks using a full XOR scan.
 raw=obj(L/'known.json');exists={x[0] for x in raw};dh=np.zeros(len(raw)+14660,dtype=np.uint64)
 dh[:len(raw)]=[x[1] for x in raw];nn=len(raw)
 pop=np.array([i.bit_count() for i in range(256)],dtype='u1')
 ledger={r['key']:r for r in rows(D/'acquisition.csv')};kept=C.defaultdict(list);states=C.Counter()
 for mode in ['pilot','A','B']:
  for d in ['oi','coco']:
   for m in plans[d]:
    if m['g']!=mode:continue
    k=key(d,m['id']);r=ledger.pop(k)
    assert r['group']==mode and r['ds']==d and int(r['rank'])==m['i']
    z=obj(L/d/(str(m['i'])+'.json'));assert z['id']==m['id']
    if 'sha' not in z:status='missing'
    elif z['sha'] in exists:status='identical'
    else:
     xor=dh[:nn]^np.uint64(z['dhash'])
     if hasattr(np,'bitwise_count'):match=bool((np.bitwise_count(xor)<=3).any())
     else:match=bool((pop[xor.view('u1').reshape(-1,8)].sum(1)<=3).any())
     status='near' if match else 'admit'
    assert status==r['state']
    if status=='admit':
     assert z['sha']==r['sha256']
     kept[d].append((m['id'],mode,k));dh[nn]=z['dhash'];nn+=1;exists.add(z['sha'])
    states[d,mode,status]+=1
 assert not ledger
 with gzip.open(D/'contracts.gz') as f:cases={q['key']:q for q in map(json.loads,f)}
 flow={r['key']:r for r in rows(D/'flow.csv')}
 assert len(flow)==sum(map(len,kept.values()))
 oi=C.defaultdict(dict)
 for r in rows(B/'papers/validation-annotations-human-imagelabels-boxable.csv'):
  assert r['Source'] in ('verification','crowdsource-verification')
  v=int(float(r['Confidence'])); assert v in (0,1)
  if key('oi',r['ImageID']) in cases:assert oi[r['ImageID']].setdefault(r['LabelName'],v)==v
 cats={n['id']:n['label_id'] for n in obj(R/'QARC-NEXT-007B/evidence/graph.json')['nodes']}
 coco=C.defaultdict(set)
 import ijson
 with zipfile.ZipFile(A/'QARC-NEXT-007B/source/annotations_trainval2017.zip') as z,z.open('annotations/instances_train2017.json') as f:
  objid=cat=None
  for pref,ev,x in ijson.parse(f):
   if pref=='annotations.item.image_id':objid=str(x)
   if pref=='annotations.item.category_id':cat=x
   if pref=='annotations.item' and ev=='end_map':
    if key('coco',objid) in cases:coco[objid].add(cat)
    objid=cat=None
 status=C.Counter();spent=0
 for ds,ax in [('oi','old601'),('coco','coco')]:
  info[ds+'_matrix']=sha(L/ds/'score/matrix.npz')
  h=np.load(L/ds/'score/matrix.npz');x=h['cos'].astype(float);ids=h['ids'].tolist();grp=h['group'].tolist()
  assert list(zip(ids,grp))==[(iid,label) for iid,label,k in kept[ds]]
  labels,edges=obj(D/'graphs.json')[ax];assert labels==h['axis'].tolist()
  src,dst=map(np.array,zip(*edges));n=len(labels)
  d=shortest_path(csr_matrix((np.ones(len(src)),(src,dst)),shape=(n,n)),directed=True,unweighted=True)
  a,b=np.nonzero((d>0)&np.isfinite(d));steps=d[a,b].astype(int)
  incoming=np.bincount(dst,minlength=n)
  if ds=='oi':
   p=obj(R/'QARC-NEXT-038/contrast.json');mu,sd=p['mu'],p['sigma']
  else:
   p=obj(R/'QARC-NEXT-007B/evidence/vit-fit-parameters.json');mu,sd=p['center'],p['scale']
  s=np.rint(expit((x-mu)/sd)*2**40).astype('int64')*25
  for i,(iid,mode,k) in enumerate(kept[ds]):
   z=flow.pop(k);r=s[i];q=sorted(range(n),key=lambda j:(-r[j],labels[j]))[:4]
   conflict=r[b]-r[a]-steps*E
   mx=int(conflict.max());admit=mx<=2*T
   fixed=np.zeros(n,dtype=bool);fixed[q]=True
   deficient=np.where(conflict>T*(2-fixed[a].astype('i8')-fixed[b].astype('i8')))[0]
   common=set(q)
   for v in deficient:common.intersection_update([int(a[v]),int(b[v])])
   alarm=admit and not common
   multi=any(incoming[j]>1 for j in q)
   assert z['group']==mode and z['ds']==ds
   assert tuple(int(z[f]) for f in ('D','K','maxgap','multi'))==(admit,alarm,mx,multi)
   num=0
   if alarm:
    # Form all cover alternatives through residual deficient endpoint clauses after withdrawal.
    pool=[]
    for mask in range(16):
     held={q[j] for j in range(4) if not (mask>>j)&1}
     candidates=set(held)|{None}
     for v in deficient:
      u,w=int(a[v]),int(b[v])
      if conflict[v]>T*((u not in held)+(w not in held)):candidates.intersection_update({u,w})
     if candidates:pool.append(mask.bit_count())
    num=pool.count(min(pool));assert int(z['sets'])==num
   take=alarm and (mode!='B' or num>1 or multi or mx*10>=3*S)
   assert int(z['take'])==take
   if take:
    case=cases.pop(k);assert case['s']==r.tolist() and case['q']==q
    y=[oi[iid].get(labels[j],-1) if ds=='oi' else (1 if cats[labels[j]] in coco[iid] else -1) for j in q]
    assert case['y']==y
    spent+=1
   status[ds,mode,'D']+=int(admit);status[ds,mode,'K']+=int(alarm);status[ds,mode,'take']+=int(take)
  h.close()
 assert not flow and not cases
 record=dict(status='PASS',cohort=info,attempts=sum(states.values()),flow=nn-len(raw),contracts=spent,screening={'/'.join(k):v for k,v in states.items()},events={'/'.join(k):v for k,v in status.items()},seconds=round(time.perf_counter()-start,2))
 (H/'flow.json').write_text(json.dumps(record,indent=2)+'\n');print(record)
if __name__=='__main__':run()
