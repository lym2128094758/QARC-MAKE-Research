"""Faithful upstream JIT scoring on same IDs, never count remade arrays as originals unless SHA matches."""
import csv,os,sys,json,hashlib,subprocess,time,shutil,traceback
from pathlib import Path
A=Path(os.getenv('QARC_ASSETS','E:/QARC-Research-Assets'));B=A/'QARC-056-065';P=A/'QARC-032-042';W=B/'same-id';W.mkdir(exist_ok=True)
H=Path(__file__).resolve().parent;U=Path(os.getenv('QARC_UPSTREAM','E:/QCRA/.qarc_sync'))
sys.path.insert(0,str(B/'lib'))
import torch,numpy as np,open_clip,PIL,torchvision
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def main():
 rows=list(csv.DictReader((P/'baseline.csv').open()))
 images={Path(z['path']).stem:z['sha256'] for z in rows if z['scope']=='primary_sample_image'}
 assert len(images)==3000
 hits=0
 for i,h in images.items():
  x=json.loads((P/'id-matched-v2'/(i+'.json')).read_bytes());p=Path(x['file'])
  assert sha(p)==x['sha'];hits+=int(h==x['sha'])
  dst=W/(i+'.jpg')
  if not dst.exists():os.link(p,dst)
  assert sha(dst)==x['sha']
 assert hits==2825 and len(list(W.glob('*.jpg')))==3000
 print('matched IDs',len(images),'bytes',hits,'torch',torch.__version__,torchvision.__version__,PIL.__version__,open_clip.__version__,np.__version__,torch.cuda.get_device_name())
 scripts=B/'scripts';scripts.mkdir(exist_ok=True)
 for name in ['qarc_paths','score_vit','score_rn50','score_m6_jpeg','score_m6_noise_blur']:
  path='paper-MAKE-E-L0/repro/scripts/'+name+'.py'
  code=subprocess.check_output(['git','-C',U,'show','dfa52ae:'+path])
  target=scripts/(name+'.py');target.write_bytes(code)
  print(name,sha(target))
 weights=A/'public-rebuild-v1/weights'
 for name in ['ViT-B-32.pt','RN50.pt']:print(name,sha(weights/name))
 os.environ.update(QARC_WORK=str(B),QARC_VAL_DIR=str(W),QARC_PAPERS_DIR=str(P/'A0/papers'),QARC_MODEL_DIR=str(weights),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
 jobs=['score_vit','score_rn50','score_m6_jpeg','score_m6_noise_blur']
 outputs=['scores601_crossfit_1000.npz','scores601_rn50_crossfit_1020.npz','m6_jpeg_crossfit.npz','m6_noise_blur_crossfit.npz']
 for j,name in enumerate(jobs):
  out=W/outputs[j];receipt=W/(name+'.ok')
  if receipt.exists() and out.exists() and sha(out)==receipt.read_text():print('cached',name);continue
  if (B/'STOP').exists() or shutil.disk_usage(B).free<2**30:raise RuntimeError('space/stop')
  if j and not (W/'score_vit.ok').exists():raise RuntimeError('no base')
  t=time.time()
  print('start',name,time.ctime(),flush=True)
  code='import sys,runpy;sys.path[:0]='+repr([str(B/'lib'),str(scripts)])+';runpy.run_path('+repr(str(scripts/(name+'.py')))+',run_name="__main__")'
  p=subprocess.run([sys.executable,'-I','-u','-c',code],cwd=B)
  if p.returncode:print('failed',name);continue
  with np.load(out) as f:
   assert f['ids'].tolist()==sorted(images) and f['scores'].shape[-2:]==(3000,601) and np.isfinite(f['scores']).all()
  receipt.write_text(sha(out))
  print('completed',name,sha(out),round(time.time()-t,2),flush=True)
 assert all((W/(n+'.ok')).exists() for n in jobs)
if __name__=='__main__':main()
