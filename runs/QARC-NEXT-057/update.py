"""Recompute only the 32-image batches touched by exact recoveries, with the frozen clean scorers."""
import sys,os,time,hashlib,csv,json,subprocess
from pathlib import Path
import numpy as np
A=Path(os.getenv('QARC_ASSETS','E:/QARC-Research-Assets'));B=A/'QARC-056-065';W=B/'same-id';C=B/'updated';C.mkdir(exist_ok=True)
H=Path(__file__).resolve().parent;D=B/'recovery'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
manifest={Path(r['path']).stem:r['sha256'] for r in csv.DictReader((A/'QARC-032-042/baseline.csv').open()) if r['scope']=='primary_sample_image'}
ids=sorted(manifest);new={p.stem for p in D.glob('*.jpg')};assert all(sha(D/(i+'.jpg'))==manifest[i] for i in new)
batches=sorted({ids.index(i)//32 for i in new});idx=[k for j in batches for k in range(32*j,min(len(ids),32*j+32))]
assert len(list((D/'recheck').glob('*.json')))==55
for k in idx:
 n=ids[k]+'.jpg';p=(D if ids[k] in new else W)/n
 if not (C/n).exists():os.link(p,C/n)
 assert sha(p)==sha(C/n)
assert len(list(C.glob('*.jpg')))==len(idx)
os.environ.update(QARC_WORK=str(B),QARC_VAL_DIR=str(C),QARC_PAPERS_DIR=str(A/'QARC-032-042/A0/papers'),QARC_MODEL_DIR=str(A/'public-rebuild-v1/weights'),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
results={}
for job,file in [('score_vit','scores601_crossfit_1000.npz'),('score_rn50','scores601_rn50_crossfit_1020.npz')]:
 t=time.time();scripts=B/'scripts'
 code='import sys,runpy;sys.path[:0]='+repr([str(B/'lib'),str(scripts)])+';runpy.run_path('+repr(str(scripts/(job+'.py')))+',run_name="__main__")'
 subprocess.run([sys.executable,'-I','-u','-c',code],cwd=B,check=True)
 z=np.load(W/file);patch=np.load(C/file);x=z['cos'].copy()
 assert z['ids'].tolist()==ids and patch['ids'].tolist()==[ids[k] for k in idx] and np.array_equal(z['mids'],patch['mids'])
 a=[i for i,k in enumerate(idx) if ids[k] not in new]
 err=float(abs(x[idx][a]-patch['cos'][a]).max());assert err<1e-6
 x[idx]=patch['cos'];perm=np.random.default_rng(2027).permutation(3000);y=np.empty_like(x);folds=[]
 for k in range(5):
  test=perm[k::5];tr=np.setdiff1d(perm,test);mu=float(x[tr].mean());sd=float(x[tr].std());folds.append([mu,sd]);y[test]=1/(1+np.exp(-(x[test]-mu)/sd))
 out=C/('updated-'+file);np.savez(out,cos=x,scores=y,ids=z['ids'],names=z['names'],mids=z['mids'])
 results[job]=dict(new=len(new),batches=len(batches),control=len(a),control_error=err,sha=sha(out),seconds=time.time()-t,folds=folds)
 print(job,results[job])
(H/'updated.json').write_text(json.dumps(results,indent=1))
