"""Local CLIP adapter. Model and media never leave the process."""
from pathlib import Path
import os,sys,hashlib,json,time,gzip
from functools import lru_cache
from .engine import solve
H=Path(__file__).resolve().parent
ASSETS=Path(os.getenv('QARC_ASSETS','E:/QARC-Research-Assets'))
META=json.loads((H/'axis.json').read_bytes())
MODES=('up','selective','minimum','weighted','learned','down','pair','raw')
WEIGHT='40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af'
@lru_cache(1)
def load():
 import torch
 p=ASSETS/'public-rebuild-v1'
 if (p/'openai-clip/clip').is_dir():sys.path.insert(0,str(p/'openai-clip'))
 import clip
 w=p/'weights/ViT-B-32.pt'
 with w.open('rb') as f:
  if hashlib.file_digest(f,'sha256').hexdigest()!=WEIGHT:raise ValueError('CLIP checkpoint checksum')
 torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 dev='cuda' if torch.cuda.is_available() else 'cpu'
 model,pre=clip.load(str(w),device=dev,jit=False);model.float().eval()
 with torch.inference_mode():
  tokens=clip.tokenize(['a photo of a '+x.lower() for x in META['names']])
  text=torch.cat([torch.nn.functional.normalize(model.encode_text(b.to(dev)).float(),dim=-1).cpu() for b in tokens.split(64)])
 return model,pre,text,dev
def predict(img,mode='up',budget=8):
 import torch,numpy as np
 from PIL import Image
 from scipy.special import expit
 t=time.perf_counter();model,pre,text,dev=load();a=time.perf_counter()
 with Image.open(img) as im:
  if im.width*im.height>40000000:raise ValueError('too many pixels')
  v=pre(im.convert('RGB')).unsqueeze(0)
 b=time.perf_counter()
 with torch.inference_mode():
  x=(torch.nn.functional.normalize(model.encode_image(v.to(dev)).float(),dim=-1).cpu()@text.T)[0].numpy()
 c=time.perf_counter()
 fit=json.loads((H.parent/'runs/QARC-NEXT-038/contrast.json').read_bytes())
 s=np.rint(expit((x.astype(float)-fit['mu'])/fit['sigma'])*2**40)/2**40
 r=solve(s,META['edges'],budget,mode)
 r.update(model='CLIP ViT-B/32',device=dev,native=x.tolist(),calibrated=s.tolist(),names=META['names'],edges=META['edges'],cuda_peak=torch.cuda.max_memory_allocated() if dev=='cuda' else 0)
 r['timing_ms'].update(load=(a-t)*1000,preprocess=(b-a)*1000,inference=(c-b)*1000,total=(time.perf_counter()-t)*1000)
 return r
def matrix(p,mode,budget):
 import numpy as np
 if p.suffix.lower()=='.npz':
  with np.load(p,allow_pickle=False) as z:
   X=np.atleast_2d(z['scores']);E=z['edges'].tolist() if 'edges' in z else META['edges']
   if 'edges' not in z and ('mids' not in z or z['mids'].tolist()!=META['axis']):raise ValueError('NPZ requires edges or aligned mids')
   for s in X:yield solve(s,E,budget,mode)
 else:
  z=json.loads(gzip.decompress(p.read_bytes()) if p.suffix=='.gz' else p.read_bytes())
  for row in z['rows']:
   s=[v/(25*2**40) for v in row['s']] if 's' in row else row['scores']
   yield dict(solve(s,z['edges'],budget,mode),rank=row.get('rank'))
