"""Offline readback by default. Run --rebuild on a disposable copy only (automatic)."""
from pathlib import Path
import subprocess as sp,time,hashlib,sys,json,shutil,os,tempfile,platform
from importlib.metadata import version
R=Path(__file__).resolve().parents[1]
D=lambda i:R/f'QARC-NEXT-{i:03d}'
if not __debug__:raise RuntimeError
def digest(p):
 b=p.read_bytes()
 return hashlib.sha256(b if p.suffix=='.gz' else b.replace(b'\r\n',b'\n')).hexdigest()
def inputs():
 files=[f'QARC-NEXT-{i:03d}/'+f for i,f in [(45,'engine.py'),(46,'frontier.py'),(46,'projection.py'),(46,'capacity.py'),(46,'orbits.py'),(49,'problem.json'),(51,'045-marginal.csv'),(51,'050-marginal.csv'),(51,'compact.py'),(51,'complete.py'),(51,'pricing.py'),(52,'label-need.json'),(52,'new-labels.csv'),(59,'dedup.json'),(66,'result.json')]]
 return sorted(set(files)|set(json.loads((D(76)/'manifest.json').read_bytes())['public']))
def main():
 import psutil
 mode='rebuild' if '--rebuild' in sys.argv else 'verify'
 base=Path(os.environ.get('QARC_WORK',str(Path(tempfile.gettempdir())/'qarc-067-080'))).resolve()/mode
 base.mkdir(exist_ok=True,parents=True)
 paths=[R/i for i in inputs()]+[p for i in range(67,81) for p in D(i).glob('*') if p.is_file() and p.suffix in ['.py','.csv','.jsonl','.gz','.json'] and p.name not in ['receipt.json','inventory.json']]
 hashes={p.relative_to(R).as_posix():digest(p) for p in paths}
 env={k:version(k) for k in ['numpy','scipy','networkx','igraph','psutil']};env['python']=platform.python_version()
 key=hashlib.sha256(json.dumps([hashes,env],sort_keys=True).encode()).hexdigest()[:16]
 B=base/key;B.mkdir(exist_ok=True)
 (B/'inputs.json').write_text(json.dumps(dict(hashes=hashes,environment=env),indent=2))
 root=R
 if mode=='rebuild':
  root=B/'sandbox'/'runs'
  for p in paths:
   if p.parent==D(70) and p.name.startswith('n'):continue
   z=root/p.relative_to(R);z.parent.mkdir(parents=True,exist_ok=True)
   if not z.exists():shutil.copyfile(p,z)
 def cmd(n,f,*args):return [f'QARC-NEXT-{n:03d}/'+f+'.py',*args]
 verify=[cmd(67,'check'),cmd(73,'audit','../QARC-NEXT-068/small.jsonl',*[f'../QARC-NEXT-070/{p.name}' for p in sorted(D(70).glob('n*.jsonl'))]),cmd(73,'cutcheck'),cmd(73,'sparsecheck'),cmd(74,'verify'),cmd(75,'verify'),cmd(75,'check_family'),cmd(75,'inverse','--check'),cmd(77,'verify'),cmd(77,'value','--check'),cmd(79,'burnside'),cmd(79,'mutate'),cmd(79,'reviewer')]
 jobs=([cmd(68,'rebuild'),cmd(70,'classify'),cmd(70,'summary'),cmd(71,'flow'),cmd(72,'implicit'),cmd(73,'sparse'),cmd(74,'weighted'),cmd(74,'swaps'),cmd(75,'replay','--check'),cmd(75,'trees','--check'),cmd(77,'schedule'),cmd(77,'value'),cmd(78,'bench'),cmd(78,'summarize')] if mode=='rebuild' else [])+verify
 report=dict(mode=mode,key=key,environment=env,results=[])
 print(mode,key,flush=True)
 for j,a in enumerate(jobs):
  token=f'{j:02d}-'+a[0].replace('/','-')[:-3];mark=B/(token+'.done')
  if mark.exists() and '--fresh' not in sys.argv:
   report['results'].append(json.loads(mark.read_bytes()));continue
  if shutil.disk_usage(B).free<500*2**20 or psutil.virtual_memory().available<400*2**20:raise RuntimeError('resource limit; resume later')
  t=time.monotonic();log=B/(token+'-'+str(time.time_ns())+'.log');proc=None
  with log.open('wb') as f:
   proc=sp.Popen([sys.executable,'-B',Path(a[0]).name,*a[1:]],cwd=(root/a[0]).parent,stdout=f,stderr=sp.STDOUT,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONUTF8='1'))
   while proc.poll() is None:
    (B/'heartbeat.json').write_text(json.dumps(dict(job=token,pid=proc.pid,alive=psutil.pid_exists(proc.pid),at=time.time(),disk=shutil.disk_usage(B).free,free=psutil.virtual_memory().available)))
    try:proc.wait(timeout=3)
    except sp.TimeoutExpired:
     if time.monotonic()-t>1200 or psutil.virtual_memory().available<200*2**20 or shutil.disk_usage(B).free<200*2**20:proc.kill();proc.wait()
  x=dict(job=token,code=proc.returncode,seconds=round(time.monotonic()-t,3),log_sha=digest(log))
  if not proc.returncode:mark.write_text(json.dumps(x))
  else:print(log.read_text(encoding='utf8',errors='replace')[-650:])
  print(token,proc.returncode,x['seconds'],flush=True)
  report['results'].append(x)
  (B/'checkpoint.json').write_text(json.dumps(report,indent=2))
 report['passed']=all(x['code']==0 for x in report['results'])
 (B/'receipt.json').write_text(json.dumps(report,indent=2))
 (B/'heartbeat.json').write_text(json.dumps(dict(alive=False,at=time.time(),passed=report['passed'])))
 if not report['passed']:raise SystemExit(1)
 print('PASS',len(jobs))
if __name__=='__main__':main()

