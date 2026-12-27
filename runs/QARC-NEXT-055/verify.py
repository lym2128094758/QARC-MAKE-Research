"""Verify a freshly unpacked archive. All computational checks occur in scratch space."""
from pathlib import Path
import sys,os,hashlib,json,tempfile,subprocess,time,shutil
if not __debug__:raise RuntimeError('Python assertions required')
H=Path(__file__).resolve().parent;R=H.parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check():
 idx=json.loads((R/'INDEX.json').read_bytes())
 for n,h in idx['files'].items():
  p=(R/n).resolve()
  if not (p.is_relative_to(R) and p.is_file() and sha(p)==h):raise RuntimeError(n)
 print('PASS archive',idx['kind'],len(idx['files']),flush=True)
 if '--index-only' in sys.argv:return
 assert idx['kind'] in ['full','core']
 jobs=[(54,'queue.py','Verify','state'),(46,'extension.py','--check'),(46,'orbits.py','--check'),(46,'capacity.py','--check'),(46,'capacity_test.py'),(51,'price_check.py'),(55,'secondary.py'),(53,'audio/singapore.py','--mode','check'),(53,'audio/casecheck.py','--check')]
 start=time.monotonic()
 with tempfile.TemporaryDirectory() as d:
  base=Path(d)
  for n in idx['files']:
   if n.startswith('runs/'):
    p=base/n;p.parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(R/n,p)
  for n,s,*args in jobs:
   p=base/'runs'/('QARC-NEXT-%03d'%n)/s
   res=subprocess.run([sys.executable,'-I','-B','-X','utf8',p,*args],cwd=d,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),timeout=1800)
   msg=res.stdout.decode('utf8','replace')
   if res.returncode:
    print(msg[-1400:],flush=True);raise RuntimeError(str(s))
   print('PASS',s,round(time.monotonic()-start,2),msg[-160:].strip(),flush=True)
  for m in ('rn','siglip','oidv2'):
   w=base/'runs/QARC-NEXT-051'
   subprocess.run([sys.executable,'-I','-B',w/'external_check.py',m],cwd=d,check=True)
   for suff in ['-structure.csv','-exceptions.json','-structure.gz']:
    name=m+suff
    assert sha(w/name)==sha(H.parent/'QARC-NEXT-051'/name),name
   print('PASS',m,'recomputed structure',flush=True)
 print('PASS all',round(time.monotonic()-start,2),flush=True)
if __name__=='__main__':check()
