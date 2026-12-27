"""ID-matched reconstruction. Private images and model scores stay on disk."""
import torch,sys,hashlib,numpy as np,time,json,subprocess
from pathlib import Path
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
H=Path(__file__).resolve().parent;A=Path(sys.argv[1]);B=A.parent/'public-rebuild-v1';W=A/'id-matched-v2'
sys.path.insert(0,str(B/'openai-clip'))
import clip
assert subprocess.check_output(['git','-C',B/'openai-clip','rev-parse','HEAD']).decode().strip()=='d05afc436d78f1c48dc0dbf8e5980a9d471f35f6'
def hashfile(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def get(row):
 assert hashfile(row['file'])==row['sha']
 with Image.open(row['file']) as im:return pre(im.convert('RGB'))
fp=B/'weights/ViT-B-32.pt'
assert hashfile(fp)=='40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af'
torch.set_num_threads(2)
device='cuda' if torch.cuda.is_available() else 'cpu'
model,pre=clip.load(str(fp),device=device,jit=False);model.eval()
rows=[json.loads(p.read_bytes()) for p in sorted(W.glob('*.json'))];assert len(rows)==3000
with np.load(B/'predictions/vit-full/scores.npz') as f:
 names=f['names'].tolist();mids=f['mids'];prior=dict(zip(f['ids'].tolist(),f['cos']))
out=A/'clip-v2';out.mkdir(exist_ok=True)
def unit(z):return torch.nn.functional.normalize(z.float(),dim=-1)
t=time.time();arr=[];done=0
with torch.inference_mode(),ThreadPoolExecutor(3) as pool:
 tok=clip.tokenize(['a photo of a '+x.lower() for x in names])
 text=torch.cat([unit(model.encode_text(x.to(device))).cpu() for x in tok.split(128)])
 for j in range(0,len(rows),64):
  a=rows[j:j+64];p=out/f'{j}.npz';key=hashlib.sha256(''.join(r['sha'] for r in a).encode()).hexdigest()
  if p.exists() and np.load(p)['key'].item()==key:cos=np.load(p)['cos']
  else:
   new=[r for r in a if r['source']!='local']
   features=unit(model.encode_image(torch.stack(list(pool.map(get,new))).to(device))).cpu()
   by=dict(zip([z['id'] for z in new],(features@text.T).numpy()))
   cos=np.stack([prior[r['id']] if r['source']=='local' else by[r['id']] for r in a])
   done+=len(new);np.savez(p,key=key,cos=cos)
  arr.append(cos);print(j+len(a),round(time.time()-t,2),flush=True)
 xx=np.vstack(arr);assert np.isfinite(xx).all() and xx.shape==(3000,601)
 np.savez(out/'scores.npz',ids=[r['id'] for r in rows],cos=xx,mids=mids)
 rec=dict(device=device,seconds=time.time()-t,peak=torch.cuda.max_memory_allocated() if device=='cuda' else None,model_sha=hashfile(fp),outputs=hashfile(out/'scores.npz'),new=done,local=sum(r['source']=='local' for r in rows),images=len(xx),torch=torch.__version__)
 (H/'inference.json').write_text(json.dumps(rec,indent=2),encoding='utf8');print(rec)
