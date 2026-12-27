"""Secondary scoring. Takes only A entries admitted under the 050 lock. No test-set access."""
import json,os,hashlib,time,sys,shutil,tarfile,collections
from pathlib import Path
import numpy as np
W=Path(__file__).resolve().parent;R=W.parent;A=Path(os.getenv('QARC_ASSETS','E:/QARC-Research-Assets'));B=A/'QARC-044-055'
def load(p):return json.loads(p.read_bytes())
def fp(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def score(ds,m,ax,run,key,bs):
 root=B/ds;dest=root/m;dest.mkdir(exist_ok=True)
 assert fp(root/'ledger.json')==load(R/'QARC-NEXT-050/inputs.json')[ds]['ledger.json']
 plan=load(root/'plan.json')
 rows=[(plan[j]['id'],root/(str(j)+'.jpg'),h) for g,j,reason,_,_,_,h in load(root/'ledger.json') if g=='A' and reason=='admit']
 assert len(rows)=={'oi':9978,'coco':992}[ds]
 store=[];t=time.time()
 for j in range(0,len(rows),bs):
  if (B/('stop-'+m)).exists() or shutil.disk_usage(B).free<5*2**30:raise RuntimeError('stop/disk')
  batch=rows[j:j+bs];p=dest/(str(j)+'.npz');h=hashlib.sha256((key+''.join(v for _,_,v in batch)+','.join(ax)).encode()).hexdigest()
  if not p.exists():
   data=[]
   for i,path,receipt in batch:
    blob=path.read_bytes();assert hashlib.sha256(blob).hexdigest()==receipt;data.append(blob)
   values=run(data)
   assert values.shape==(len(data),len(ax)) and np.isfinite(values).all()
   tmp=p.with_suffix('.part.npz');np.savez(tmp,raw=values,key=h);tmp.replace(p)
  with np.load(p) as z:assert z['key'].item()==h;store.append(z['raw'])
  if j%(bs*5)==0:print(ds,m,j+len(batch),round(time.time()-t,2),flush=True)
 np.savez(dest/'matrix.npz',ids=[i for i,_,_ in rows],axis=ax,raw=np.vstack(store))
 print('done',ds,m,len(rows),fp(dest/'matrix.npz'),time.time()-t,flush=True)
def supervised():
 import tensorflow as tf
 p=A/'QARC-NEXT-009';weights='oidv2-resnet_v1_101.ckpt';ck=A/'QARC-NEXT-009-followup/official-graph';info=load(R/'QARC-NEXT-009/evidence/supervised-forward.json')
 tar=p/(weights+'.tar.gz');assert fp(tar)==info['archive_sha256'] and fp(p/'oidv2-mids.txt')==info['axis_sha256']
 with tarfile.open(tar,'r:gz') as z:
  for suff in ('.meta','.index','.data-00000-of-00001'):
   with z.extractfile(weights+suff) as f:assert hashlib.file_digest(f,'sha256').hexdigest()==fp(ck/(weights+suff))
 mids=(p/'oidv2-mids.txt').read_text().splitlines();ax=load(R/'QARC-NEXT-045/graphs.json')['common'][0];cols=[mids.index(x) for x in ax]
 graph=tf.Graph();config=tf.compat.v1.ConfigProto(device_count={'GPU':0},intra_op_parallelism_threads=5,inter_op_parallelism_threads=2)
 with graph.as_default(),tf.compat.v1.Session(config=config) as session:
  c=tf.compat.v1.train.import_meta_graph(str(ck/(weights+'.meta')),clear_devices=True);c.restore(session,str(ck/weights))
  image=graph.get_tensor_by_name('input_values:0');logits=graph.get_tensor_by_name('multi_predictions:0').op.inputs[0]
  def run(blobs):return np.stack([session.run(logits,feed_dict={image:[b]})[cols] for b in blobs])
  print(tf.__version__,info['archive_sha256'],flush=True)
  score('oi','oidv2',ax,run,info['archive_sha256'],50)
def siglip():
 import torch,io
 from PIL import Image
 sys.path.insert(0,str(R/'QARC-NEXT-006'))
 from infer import load_engine
 recipe=load(R/'QARC-NEXT-006/protocol.json')['inference']
 torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 with torch.inference_mode():
  for ds in ['oi','coco']:
   if ds=='oi':
    z=np.load(A/'public-rebuild-v1/predictions/vit-full/scores.npz');names=z['names'].tolist();ax=z['mids'].tolist()
   else:
    nodes=load(R/'QARC-NEXT-007B/evidence/graph.json')['nodes'];names=[r['prompt_name'] for r in nodes];ax=[r['id'] for r in nodes]
   encode,check,scale,bias,engine=load_engine(A,recipe,'siglip',names,'cuda')
   called=[]
   def run(blobs):
    imgs=[Image.open(io.BytesIO(b)).convert('RGB') for b in blobs];result=encode(imgs)
    if not called:
     err=check(imgs,result);print('official error',err);assert err<.0001;called.append(True)
    return result
   print(engine,flush=True);score(ds,'siglip',ax,run,engine['weights_sha256'],32)
   (B/ds/'siglip/params.json').write_text(json.dumps(dict(scale=scale,bias=bias,engine=engine)))
   print('peak',torch.cuda.max_memory_allocated(),flush=True);del encode,check,run
if __name__=='__main__':{'siglip':siglip,'oidv2':supervised}[sys.argv[1]]()
