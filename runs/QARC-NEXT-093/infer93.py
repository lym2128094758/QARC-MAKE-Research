from pathlib import Path
import os,json,sys,hashlib,csv,collections,time,gzip
H=Path(__file__).resolve().parent;R=H.parent
A=Path(os.getenv('QARC_ASSETS','E:/QARC-Research-Assets'));P=A/'public-rebuild-v1';C=A/'NEXT081/093'
from scipy.special import expit
import numpy as np,torch
torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
def read(p):return json.loads(p.read_bytes())
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(data,domain):
 p=H/(domain+'.json.gz');b=gzip.compress(json.dumps(data,separators=(',',':')).encode(),mtime=0)
 if p.exists():assert gzip.decompress(p.read_bytes())==gzip.decompress(b)
 else:p.write_bytes(b)
 print(domain,len(data['rows']),time.monotonic()-tt,'seconds',torch.cuda.max_memory_allocated(),'CUDA bytes',sha(p),flush=True)
def integer(x,mu,sd):return (np.rint(expit((x.astype(float)-mu)/sd)*2**40).astype(np.int64)*25).tolist()
def visual():
 from PIL import Image
 sys.path.insert(0,str(P/'openai-clip'))
 import clip
 vi=read(H/'admission.json');assert vi['lock']==sha(H/'visual-lock.json')
 axis,edges=read(R/'QARC-NEXT-045/graphs.json')['old601'];fit=read(R/'QARC-NEXT-038/contrast.json')
 plan=read(C/'plan.json');rows=[x for x in read(H/'ledger.json') if x['status']=='admit']
 assert vi['commitment']==hashlib.sha256(json.dumps([r['id'] for r in plan]).encode()).hexdigest()
 yy=collections.defaultdict(dict);ids={plan[x['rank']]['id'] for x in rows}
 with (P/'papers/validation-annotations-human-imagelabels-boxable.csv').open(encoding='utf-8-sig') as f:
  for r in csv.DictReader(f):
   if r['ImageID'] in ids:yy[r['ImageID']][r['LabelName']]=int(float(r['Confidence']))
 w=P/'weights/ViT-B-32.pt';assert sha(w)=='40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af'
 model,pre=clip.load(str(w),device='cuda',jit=False);model.float().eval()
 with np.load(P/'predictions/vit-full/scores.npz',allow_pickle=False) as z:
  assert z['mids'].tolist()==axis;names=z['names'].tolist()
 def norm(x):return torch.nn.functional.normalize(x.float(),dim=-1)
 with torch.inference_mode():
  text=torch.cat([norm(model.encode_text(z.cuda())).cpu() for z in clip.tokenize(['a photo of a '+x.lower() for x in names]).split(128)])
  out=[]
  for i in range(0,len(rows),32):
   group=rows[i:i+32];batch=[]
   for r in group:
    p=C/'oi'/f"{r['rank']}.jpg";assert sha(p)==r['sha']
    with Image.open(p) as im:batch.append(pre(im.convert('RGB')))
   x=(norm(model.encode_image(torch.stack(batch).cuda())).cpu()@text.T).numpy();assert np.isfinite(x).all()
   for r,s in zip(group,integer(x,fit['mu'],fit['sigma'])):
    out.append(dict(rank=r['rank'],s=s,known={axis.index(k):v for k,v in yy[plan[r['rank']]['id']].items() if k in axis}))
 save(dict(axis=axis,edges=edges,rows=out),'visual')
def audio():
 sys.path.insert(0,str(R/'QARC-NEXT-010'))
 from audio_score import provider,waveform
 base=A/'QARC-NEXT-010';cfg=read(base/'audio-admitted-local.json');assert sha(base/'audio-admitted-local.json')==read(R/'QARC-NEXT-010/audio-freeze.json')['admitted_manifest_sha256']
 fit=read(R/'QARC-NEXT-010/evidence/audio-score-summary.json')['fit_reconstruction'][-1];assert fit['fit_groups']==100
 axis=cfg['mids'];edges=[[axis.index(u),axis.index(v)] for u,v in cfg['edges']]
 idx=[cfg['ast_output_indices'][m] for m in axis]
 D=C/'audio';plan=read(D/'plan.json');ad=read(H/'audio-admission.json');assert ad['lock']==sha(H/'audio-lock.json') and ad['plan']==sha(D/'plan.json')
 rows=[x for x in read(H/'audio-ledger.json') if x['status']=='admit'];out=[]
 encode,env=provider(A,'cuda');print(env,flush=True)
 for i in range(0,len(rows),4):
  group=rows[i:i+4];raw=[]
  for r in group:
   p=D/(plan[r['rank']]['id']+'.wav');assert sha(p)==r['sha'];raw.append(waveform(p))
  x=encode(raw,smoke=(i==0))[:,idx]
  for r,s in zip(group,integer(x,fit['mean'],fit['std'])):
   out.append(dict(rank=r['rank'],s=s,known={axis.index(k):1 for k in plan[r['rank']]['direct_mids'] if k in axis}))
 save(dict(axis=axis,edges=edges,rows=out),'audio')
if __name__=='__main__':
 tt=time.monotonic();print(torch.__version__,torch.cuda.get_device_name(),flush=True)
 {'visual':visual,'audio':audio}[sys.argv[1]]()
