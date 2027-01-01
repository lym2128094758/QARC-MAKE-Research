import os,sys,json,csv,gzip,hashlib,time,collections
from pathlib import Path
import numpy as np, torch
from scipy.special import expit
H=Path(__file__).resolve().parent; ROOT=Path('E:/QARC-Research-Assets');P=ROOT/'public-rebuild-v1';M=ROOT/'NEXT117/media'
torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def integer(x,mu,sd):return (np.rint(expit((x.astype(float)-mu)/sd)*2**40).astype(np.int64)*25).tolist()
lock=json.loads((H/'visual-lock.json').read_text(encoding='utf8')); assert lock['n']==511 and lock['status'].startswith('FROZEN_UNSCORED_VALID')
rows=list(csv.DictReader((H/'visual-queue.csv').open(encoding='utf8'))); assert len(rows)==511
# Existing 093 model, graph, vocabulary and calibration
axis,edges=json.loads((ROOT/'NEXT081/recheck081/runs/QARC-NEXT-045/graphs.json').read_text(encoding='utf8'))['old601'] if (ROOT/'NEXT081/recheck081/runs/QARC-NEXT-045/graphs.json').exists() else json.loads((ROOT/'NEXT081/packagefull/runs/QARC-NEXT-045/graphs.json').read_text(encoding='utf8'))['old601']
fit=json.loads((ROOT/'NEXT081/packagefull/runs/QARC-NEXT-038/contrast.json').read_text(encoding='utf8'))
# 093 implementation had this exact public model and tokenizer.
sys.path.insert(0,str(P/'openai-clip'));import clip
from PIL import Image
w=P/'weights/ViT-B-32.pt'; assert w.exists()
model,pre=clip.load(str(w),device='cuda',jit=False);model.float().eval()
with np.load(P/'predictions/vit-full/scores.npz',allow_pickle=False) as z:names=z['names'].tolist(); assert z['mids'].tolist()==axis
def norm(x):return torch.nn.functional.normalize(x.float(),dim=-1)
with torch.inference_mode():
 text=torch.cat([norm(model.encode_text(z.cuda())).cpu() for z in clip.tokenize(['a photo of a '+x.lower() for x in names]).split(128)])
 out=[];t=time.monotonic()
 for st in range(0,len(rows),32):
  group=rows[st:st+32];ims=[]
  for r in group:
   p=M/(r['image_id']+'.jpg');assert p.exists();ims.append(pre(Image.open(p).convert('RGB')))
  x=(norm(model.encode_image(torch.stack(ims).cuda())).cpu()@text.T).numpy()
  for r,s in zip(group,integer(x,fit['mu'],fit['sigma'])):out.append({'rank':int(r['rank']),'s':s,'known':{}})
 z={'axis':axis,'edges':edges,'rows':out,'model':'OpenAI CLIP ViT-B/32 FP32','calibration':'NEXT-038 contrast','queue_sha256':sha(H/'visual-queue.csv'),'media_count':len(rows)}
 b=gzip.compress(json.dumps(z,separators=(',',':')).encode(),mtime=0);(H/'visual.json.gz').write_bytes(b);(H/'inference.log').write_text(json.dumps({'python':sys.version,'torch':torch.__version__,'cuda':torch.cuda.get_device_name(),'seconds':time.monotonic()-t,'cuda_bytes':torch.cuda.max_memory_allocated(),'sha256':sha(H/'visual.json.gz')},indent=2),encoding='utf8');print(len(out),time.monotonic()-t,torch.cuda.max_memory_allocated(),sha(H/'visual.json.gz'))
