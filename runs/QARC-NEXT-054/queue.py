"""Portable offline research queue. Each task reads a private scratch snapshot, including its own verifier."""
from pathlib import Path
import sys,os,json,hashlib,time,subprocess,shutil,threading,ctypes,platform,datetime,traceback
H=Path(__file__).resolve().parent;R=H.parent;manifest=H/'lock.json'
if not __debug__:raise RuntimeError('checks require assertions')
def f(n,s):return 'QARC-NEXT-%03d/'%n+s
def raw(p):
 v=p.read_bytes()
 return v.replace(b'\r\n',b'\n') if p.suffix in ('.py','.ps1','.csv','.json','.md') else v
def digest(v):return hashlib.sha256(v).hexdigest()
def spec():
 jobs=[[44,'small.py'],[44,'game.py'],[46,'real.py'],[46,'frontier.py','--check'],[49,'verify49.py'],[51,'verify_games.py'],[53,'audio/density.py','--check'],[53,'audio/space.py','--check']]
 for n in ['045','050']:
  for a in ['audit','compare','challenge']:jobs.append([54,'audit/'+a+'.py',n])
 jobs+=[[46,'verify.py','--check']]
 files=set(f(n,p) for n,p,*_ in jobs)
 for n,s in {36:'axis.json logits.npz conditions.csv',37:'cohort.json features.npz raw_validation_scores.npy conditions.csv',43:'positions.jsonl.gz',44:'game.json',46:'projection.py tree_dp.py finite.json proof-input.json.gz families.json frontier.json.gz frontier.csv',49:'problem.json minimum.csv sign.csv simulation.jsonl.gz',50:'PLAN.json flow.csv',53:'audio/space.json audio/space.jsonl.gz audio/density.json',54:'queue.py run.ps1'}.items():
  files.update(f(n,p) for p in s.split())
 for n in [45,50]:
  files.update(f(n,p) for p in 'contracts.gz decisions.gz graphs.json membership.csv statistics.csv'.split())
  files.update([f(47,'%03d-risk.gz'%n),f(52,'%03d-estimates.csv'%n),f(51,'%03d-certificate.gz'%n),f(51,'%03d-marginal.csv'%n)])
 return dict(crlf=[k for k in sorted(files) if (R/k).read_bytes()!=raw(R/k)],jobs=jobs,sha256={k:digest(raw(R/k)) for k in sorted(files)})
def save(p,z):
 tmp=p.with_suffix('.'+str(os.getpid())+'.tmp');tmp.write_text(json.dumps(z,ensure_ascii=False,indent=1),encoding='utf8');tmp.replace(p)
def get(p):return json.loads(p.read_bytes()) if p.exists() else {}
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def resource():
 st=dict(utc=stamp(),pid=os.getpid(),disk_free=shutil.disk_usage(B).free)
 if os.name=='nt':
  buf=ctypes.create_string_buffer(64);ctypes.c_uint32.from_buffer(buf).value=64
  if ctypes.windll.kernel32.GlobalMemoryStatusEx(buf):st['ram_free']=ctypes.c_ulonglong.from_buffer(buf,16).value
 try:st['gpu_MiB_load']=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'],timeout=4,text=True,stderr=subprocess.DEVNULL).strip()
 except Exception:st['gpu_MiB_load']=None
 return st
def run():
 import numpy,scipy
 import tempfile
 if os.name=='nt':
  import msvcrt
  handle=(B/'queue.lock').open('a+b');handle.seek(0);msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
 else:
  import fcntl
  handle=(B/'queue.lock').open('a+b');fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
 lock=get(manifest);current=spec();assert lock['sha256']==current['sha256'] and lock['jobs']==current['jobs'],'input/code mismatch'
 pin=digest(raw(manifest)+repr([sys.version,numpy.__version__,scipy.__version__,platform.machine()]).encode())
 prev=get(state);result=prev.get('results',{}) if prev.get('pin')==pin and act=='Resume' else {}
 run_id=str(time.time_ns());stop.unlink(missing_ok=True);t=time.time()
 doc=dict(status='running',id=run_id,pin=pin,python=platform.python_version(),numpy=numpy.__version__,scipy=scipy.__version__,results=result,started=stamp(),jobs=len(lock['jobs']),skipped=0)
 def record():
  doc['elapsed']=round(time.time()-t,3);save(state,doc);save(B/(run_id+'.json'),doc)
 done=threading.Event()
 def pulse():
  while not done.is_set():
   v=resource();save(B/'heartbeat.json',v)
   with (B/'monitor.jsonl').open('a') as g:g.write(json.dumps(v)+'\n')
   done.wait(8)
 thread=threading.Thread(target=pulse,daemon=True);thread.start()
 record()
 try:
  with tempfile.TemporaryDirectory(dir=B) as tmp:
   root=Path(tmp)/'runs'
   for k,h in lock['sha256'].items():
    src=R/k;dst=root/k;dst.parent.mkdir(parents=True,exist_ok=True);data=raw(src)
    # For older raw-byte checks, preserve the original CSV line endings if available.
    if k in lock['crlf']:data=data.replace(b'\n',b'\r\n')
    dst.write_bytes(data);assert digest(raw(dst))==h
   for i,(n,script,*args) in enumerate(lock['jobs']):
    name=f'{i:02}-{n}-{Path(script).stem}';old=result.get(name,{})
    if stop.exists():break
    if old.get('ok') and (B/old['file']).exists() and digest((B/old['file']).read_bytes())==old['sha']:doc['skipped']+=1;continue
    doc['current']=name;record()
    for retry in range(2):
     info=resource()
     for wait in range(120):
      if info.get('ram_free',2**30)>=256*2**20 or stop.exists():break
      time.sleep(2);info=resource()
     if stop.exists():break
     if info['disk_free']<2**30 or info.get('ram_free',2**30)<256*2**20:raise RuntimeError('insufficient resources')
     p=B/(run_id+'-'+name+'-'+str(retry)+'.log');tic=time.time()
     env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
     with p.open('wb') as log:
      worker=subprocess.Popen([sys.executable,'-I','-B','-X','utf8',root/f(n,script),*args],cwd=B,env=env,stdout=log,stderr=subprocess.STDOUT)
      while worker.poll() is None:
       if time.time()-tic>600:
        worker.terminate();worker.wait();break
       time.sleep(.2)
     result[name]=dict(ok=worker.returncode==0,seconds=round(time.time()-tic,3),file=p.name,sha=digest(p.read_bytes()),attempt=retry+1)
     record()
     if worker.returncode==0 or stop.exists():break
  doc['status']='stopped' if stop.exists() else 'pass' if len(result)==doc['jobs'] and all(z['ok'] for z in result.values()) else 'failed'
 except BaseException:
  doc['status']='interrupted';doc['error']=traceback.format_exc();raise
 finally:
  done.set();thread.join(6);doc['finished']=stamp();record();handle.close()
 print(doc['status'],doc['skipped'],doc['elapsed'])
 if doc['status']!='pass':raise SystemExit(2)
if __name__=='__main__':
 act=sys.argv[1]
 if act=='Lock':
  if manifest.exists():raise FileExistsError(manifest)
  save(manifest,spec());sys.exit()
 B=Path(sys.argv[2]).resolve();B.mkdir(exist_ok=True,parents=True);state=B/'state.json';stop=B/'STOP'
 if act=='Stop':stop.touch();print('stop requested')
 elif act in ('Status','Report'):
  z=get(state);res=z.pop('results',{});print(json.dumps([z,get(B/'heartbeat.json'),{k:v['ok'] for k,v in res.items()}],indent=1))
  if act=='Report':(B/'report.md').write_text('# 核验记录\n\n'+z.get('status','pending')+'\n\n'+'\n'.join(f"- {k}  {v['ok']}  {v['seconds']} s" for k,v in res.items()),encoding='utf8')
 elif act in ('Start','Resume','Verify'):run()
 else:raise ValueError(act)
