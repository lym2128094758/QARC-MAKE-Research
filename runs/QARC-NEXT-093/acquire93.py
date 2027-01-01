"""Only CC BY validation IDs. Do not distribute the local cache or IDs."""
from pathlib import Path
import json,sys,hashlib,os,csv,time,collections,concurrent.futures
H=Path(__file__).resolve().parent;R=H.parent
sys.path.insert(0,str(R/'QARC-NEXT-050'))
import acquire as old
import numpy as np
A=old.A;P=old.P;B=old.B;C=A/'NEXT081'/'093';(C/'oi').mkdir(parents=True,exist_ok=True)
def sha(x):return hashlib.sha256(x).hexdigest()
def read(p):return json.loads(p.read_bytes())
def rows(p):
 with p.open(encoding='utf-8-sig') as f:yield from csv.DictReader(f)
def dump(p,x):
 b=json.dumps(x,indent=1).encode()
 if p.exists():assert p.read_bytes()==b
 else:p.write_bytes(b)
def start():
 cfg=read(H/'visual-lock.json');prior=set();sources={}
 M=P/'papers/validation-images-with-rotation.full.csv'
 assert sha(M.read_bytes())==read(R/'QARC-NEXT-054/audit/flow.json')['cohort']['oi_source']
 for r in rows(R/'QARC-NEXT-054/audit/overlap.csv'):
  if r['source']!='oi':continue
  p=A/r['table'];assert '007' not in p.as_posix()
  assert sha(p.read_bytes())==r['sha256']
  with np.load(p,allow_pickle=False) as z:
   ids=set(str(i) for i in z['ids']);prior.update(ids);sources[r['table']]=len(ids)
 prior.update(x.stem for x in (A/'QARC-056-065/same-id').glob('*.jpg'))
 prior.update(x['id'] for x in read(B/'oi/plan.json'))
 pool={r['ImageID']:r for r in rows(M) if r['Subset']=='validation' and r['License'].split('://')[-1].strip('/')=='creativecommons.org/licenses/by/2.0' and r['ImageID'] not in prior}
 ids=sorted(pool,key=lambda i:sha(('NEXT093:oi:'+i).encode()))[:cfg['n_attempts']]
 assert len(ids)==cfg['n_attempts'] and not set(ids)&prior
 plan=[dict(id=i,ds='oi',g='new',i=j,urls=['https://open-images-dataset.s3.amazonaws.com/validation/'+i+'.jpg','https://live.staticflickr.com/'+'/'.join(pool[i]['Thumbnail300KURL'].split('/')[-2:])]) for j,i in enumerate(ids)]
 dump(C/'plan.json',plan)
 dump(H/'admission.json',dict(frame=len(pool),excluded_union=len(prior),historical_tables=sources,all_new_vs_known=True,commitment=sha(json.dumps(ids).encode()),lock=sha((H/'visual-lock.json').read_bytes())))
 known=read(B/'known.json')
 for name in ['oi','coco']:
  base=B/name
  for r in read(base/'plan.json'):
   x=read(base/(str(r['i'])+'.json'))
   if 'sha' in x:known.append([x['sha'],x['dhash']])
 Hs={x for x,_ in known};dhs={h for _,h in known};old.B=C
 t=time.time();ledger=[];accepted=[]
 with concurrent.futures.ThreadPoolExecutor(6) as pool:
  for j,x in enumerate(pool.map(old.download,plan)):
   s=x.get('sha');dh=x.get('dhash')
   status='missing' if not s else 'identical' if s in Hs else 'near' if any((h^dh).bit_count()<=3 for h in dhs) else 'admit'
   if status=='admit':Hs.add(s);dhs.add(dh);accepted.append(j)
   ledger.append(dict(rank=j,key=sha(('093:'+x['id']).encode())[:20],status=status,source=x.get('source'),errors=x['errors'],sha=s))
   if (j+1)%32==0:print(j+1,len(accepted),round(time.time()-t,1),flush=True)
 dump(C/'accepted.json',accepted);dump(H/'ledger.json',ledger)
 print(collections.Counter(r['status'] for r in ledger))
if __name__=='__main__':start()
