"""Offline verification queue. No network, signatures, original media or access to private mappings."""
import hashlib,json,subprocess,sys,os,time,platform,traceback,shutil,datetime
from pathlib import Path
R=Path(__file__).resolve().parents[2]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 if not __debug__:raise RuntimeError('do not use -O')
 mode=sys.argv[1] if len(sys.argv)>1 else 'Verify';state=R/'receipts';state.mkdir(exist_ok=True)
 status=state/'last.json';stop=state/'STOP'
 if mode=='Status':print(status.read_text() if status.exists() else 'pending');return
 if mode=='Stop':stop.touch();return
 if mode=='Report':
  d=json.loads(status.read_bytes());print(json.dumps({k:v['state'] for k,v in d['results'].items()},indent=2));return
 assert mode in ('Verify','Resume','Start')
 lock=(state/'lock').open('a+b');lock.seek(0)
 if os.name=='nt':
  import msvcrt
  msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
 else:
  import fcntl
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 stop.unlink(missing_ok=True)
 logdir=state/str(time.time_ns());logdir.mkdir()
 previous=json.loads(status.read_bytes()) if status.exists() and mode=='Resume' else {}
 doc=dict(start=datetime.datetime.now(datetime.timezone.utc).isoformat(),os=platform.system(),arch=platform.machine(),python=platform.python_version(),state='running',results={})
 def save():
  doc['heartbeat']=time.time()
  for dest in [status,logdir/'receipt.json']:
   p=dest.with_suffix('.part');p.write_text(json.dumps(doc,indent=1),encoding='utf8');p.replace(dest)
 save()
 try:
  assert sys.version_info[:2]==(3,12)
  import scipy,numpy,networkx
  doc['versions']=[numpy.__version__,scipy.__version__,networkx.__version__]
  assert doc['versions']==['2.3.5','1.16.3','3.5']
  mf=R/'INDEX.json';doc['index']=sha(mf);idx=json.loads(mf.read_bytes())['files']
  for n,h in idx.items():
   p=(R/n).resolve();assert p.is_relative_to(R) and sha(p)==h,n
  doc['files']=len(idx);save()
  jobs=[(58,'verify.py','highs-ds',1),(58,'verify.py','highs-ipm',2),(62,'flow.py','',1),(58,'tables.py','--check',1),(60,'verify.py','',1),(61,'portable.py','',1),(61,'avian_audit.py','--check',1),(64,'check.py','',1)]
  for n,file,arg,threads in jobs:
   if stop.exists():break
   name=f'{n}-{Path(file).stem}-{threads}';before=previous.get('results',{}).get(name,{})
   if previous.get('index')==doc['index'] and previous.get('python')==doc['python'] and previous.get('versions')==doc['versions'] and before.get('state')=='PASS' and (state/before['log']).is_file() and sha(state/before['log'])==before['sha']:
    doc['results'][name]=before;save();continue
   if shutil.disk_usage(state).free<100*1024**2:raise RuntimeError('disk')
   for attempt in range(2):
    doc['current']=name;save();p=logdir/(name+str(attempt)+'.log');t=time.monotonic()
    env={**os.environ,**{k:str(threads) for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']}}
    with p.open('wb') as f:
     worker=subprocess.Popen([sys.executable,'-I','-B','-X','utf8',R/'runs'/('QARC-NEXT-%03d'%n)/file,*([arg] if arg else [])],cwd=logdir,env=env,stdout=f,stderr=subprocess.STDOUT)
     while worker.poll() is None:
      if time.monotonic()-t>900:worker.terminate();worker.wait();break
      time.sleep(.35);save()
    ok=worker.returncode==0;doc['results'][name]=dict(state='PASS' if ok else 'FAIL',attempt=attempt+1,seconds=round(time.monotonic()-t,3),log=p.relative_to(state).as_posix(),sha=sha(p));save()
    if ok or stop.exists():break
   print(name,doc['results'][name]['state'],flush=True)
  doc['state']='stopped' if stop.exists() else 'PASS' if len(doc['results'])==len(jobs) and all(x['state']=='PASS' for x in doc['results'].values()) else 'FAIL'
 except BaseException:
  doc['state']='ERROR';doc['error']=traceback.format_exc();raise
 finally:
  doc['finish']=datetime.datetime.now(datetime.timezone.utc).isoformat();save();lock.close()
 print(doc['state'])
 if doc['state']!='PASS':raise SystemExit(1)
if __name__=='__main__':main()
