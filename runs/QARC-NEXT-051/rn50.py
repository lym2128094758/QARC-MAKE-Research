"""Deterministic near-duplicate filter and local FP32 CLIP scoring in resumable batches."""
import sys,os,json,hashlib,time,collections,concurrent.futures,shutil
from pathlib import Path
H=Path(__file__).resolve().parent;sys.path.insert(0,str(H.parent/'QARC-NEXT-050'))
from acquire import P,A,B,C,sha,np,Image
sys.path.insert(0,str(P/'openai-clip'))
import torch,clip
def eligible(ds):
 seen=set();buckets=collections.defaultdict(set)
 def add(s,h):
  seen.add(s)
  for j in range(4):buckets[j,h>>(16*j)&65535].add(h)
 def near(h):
  return any((h^z).bit_count()<=3 for j in range(4) for z in buckets[j,h>>(16*j)&65535])
 for s,h in json.loads((B/'known.json').read_bytes()):add(s,h)
 # same group across datasets before advancing to next group
 streams=[json.loads((B/d/'plan.json').read_bytes()) for d in ['oi','coco']]
 rows=[];ledger=[]
 for g in ['pilot','A','B']:
  for stream in streams:
   for row in stream:
    if row['g']!=g:continue
    d=row['ds'];p=B/d/(str(row['i'])+'.json')
    if not p.exists():
     if 'partial' in sys.argv:return rows,None
     raise FileNotFoundError(p)
    v=json.loads(p.read_bytes());assert all(v[k]==row[k] for k in row)
    reason='missing' if 'sha' not in v else 'identical' if v['sha'] in seen else 'near' if near(v['dhash']) else 'admit'
    if reason=='admit':
     add(v['sha'],v['dhash'])
     if d==ds:rows.append(v)
    if d==ds:ledger.append([g,v['i'],reason,v.get('source'),v.get('n'),v['errors'],v.get('sha')])
 return rows,ledger
def load(r):
 p=B/r['ds']/(str(r['i'])+'.jpg')
 assert sha(p.read_bytes())==r['sha']
 with Image.open(p) as im:return pre(im.convert('RGB'))
def norm(x):return torch.nn.functional.normalize(x.float(),dim=-1)
t=time.time();w=P/'weights/RN50.pt'
with w.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()=='afeb0e10f9e5a86da6080e35cf09123aca3b358a0c3e3b6c78a7b63bc04b6762'
torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
model,pre=clip.load(str(w),device='cuda',jit=False);model.float().eval()
with torch.inference_mode(),concurrent.futures.ThreadPoolExecutor(3) as pool:
 for ds in ['oi','coco']:
  dst=B/ds/'rn50';dst.mkdir(exist_ok=True)
  if ds=='oi':
   with np.load(P/'predictions/vit-full/scores.npz') as f:names=f['names'].tolist();ax=f['mids'].tolist()
  else:
   g=json.loads((H.parent/'QARC-NEXT-007B/evidence/graph.json').read_bytes())['nodes'];ax=[v['id'] for v in g];names=[v['prompt_name'] for v in g]
  tok=clip.tokenize(['a photo of a '+x.lower() for x in names]);text=torch.cat([norm(model.encode_text(z.cuda())).cpu() for z in tok.split(128)])
  rows,ledger=eligible(ds);mat=[];computed=0
  for j in range(0,len(rows),64):
   group=rows[j:j+64]
   if len(group)<64 and ledger is None:break
   key=sha(('FP32-v1'+''.join(x['sha'] for x in group)).encode()+text.numpy().tobytes());f=dst/(str(j)+'.npz')
   if f.exists():
    with np.load(f) as z:assert z['key'].item()==key;arr=z['cos']
   else:
    if (B/'stop').exists() or shutil.disk_usage(B).free<5*2**30:raise RuntimeError('stop/disk')
    arr=(norm(model.encode_image(torch.stack(list(pool.map(load,group))).cuda())).cpu()@text.T).numpy()
    assert np.isfinite(arr).all()
    tmp=f.with_suffix('.part.npz');np.savez(tmp,key=key,cos=arr);tmp.replace(f);computed+=len(arr)
   mat.append(arr)
  print(ds,len(rows),computed,time.time()-t,torch.cuda.max_memory_allocated(),flush=True)
  if ledger is not None:
   np.savez(dst/'matrix.npz',cos=np.vstack(mat),ids=[x['id'] for x in rows],group=[x['g'] for x in rows],axis=ax)
   assert json.dumps(ledger)==(B/ds/'ledger.json').read_text()
   print(ds,collections.Counter((g,r) for g,i,r,*_ in ledger),flush=True)
