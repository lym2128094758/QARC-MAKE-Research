"""Development perturbations, never used to select locked parameters."""
from pathlib import Path
import os,sys,json,gzip,time,hashlib,io
import torch,numpy as np
from PIL import Image,ImageFilter
from scipy.special import expit
H=Path(__file__).resolve().parent;R=H.parent
A=Path(os.getenv('QARC_ASSETS','E:/QARC-Research-Assets'));P=A/'public-rebuild-v1'
sys.path.insert(0,str(P/'openai-clip'));import clip
W=P/'weights/ViT-B-32.pt';assert hashlib.file_digest(W.open('rb'),'sha256').hexdigest()=='40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af'
fit=json.loads((R/'QARC-NEXT-038/contrast.json').read_bytes())
z=json.load(gzip.open(R/'QARC-NEXT-093/visual.json.gz'))
with np.load(P/'predictions/vit-full/scores.npz') as f:
 assert f['mids'].tolist()==z['axis'];names=f['names'].tolist()
torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
model,pre=clip.load(str(W),device='cuda',jit=False);model.float().eval()
def norm(x):return torch.nn.functional.normalize(x.float(),dim=-1)
with torch.inference_mode():
 text=torch.cat([norm(model.encode_text(v.cuda())).cpu() for v in clip.tokenize(['a photo of a '+n.lower() for n in names]).split(128)])
 for treatment in ['jpeg50','blur1','noise4']:
  p=H/(treatment+'.json.gz')
  if p.exists():continue
  t=time.monotonic();out=[]
  for i in range(0,96,16):
   batch=[]
   for j in range(i,i+16):
    with Image.open(A/'NEXT081/093/oi'/f'{j}.jpg') as f:im=f.convert('RGB')
    if treatment=='jpeg50':
     b=io.BytesIO();im.save(b,format='JPEG',quality=50);im=Image.open(b).convert('RGB')
    elif treatment=='blur1':im=im.filter(ImageFilter.GaussianBlur(1))
    else:
     v=np.asarray(im);im=Image.fromarray(np.clip(v+np.random.default_rng(j).normal(0,4,v.shape).astype('int16'),0,255).astype('uint8'))
    batch.append(pre(im))
   x=(norm(model.encode_image(torch.stack(batch).cuda())).cpu()@text.T).numpy()
   out.extend(np.rint(expit((x.astype(float)-fit['mu'])/fit['sigma'])*2**40).astype('int64').tolist())
  p.write_bytes(gzip.compress(json.dumps(out).encode(),mtime=0))
  print(treatment,len(out),round(time.monotonic()-t,3),torch.cuda.max_memory_allocated(),flush=True)
