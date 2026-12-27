"""Restartable public/internal rerun queue. No writes to inputs or historical outputs."""
import sys,subprocess,os,pathlib,time,hashlib,json,platform,shutil,tempfile,datetime,threading,socket,argparse,urllib.request
from pathlib import Path
H=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('action',choices=['Start','Status','Resume','Verify','Report'])
parser.add_argument('--repo',type=Path,default=H.parents[1])
parser.add_argument('--state',type=Path,default=Path.home()/'QARC-041-replay')
parser.add_argument('--baseline',type=Path);parser.add_argument('--pin',type=Path,default=H/'input-sha.json')
parser.add_argument('--full',action='store_true')
a=parser.parse_args();R=a.repo.resolve();S=a.state.resolve();S.mkdir(parents=True,exist_ok=True)
def digest(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(name,x):
 p=S/name;t=p.with_suffix('.pending');t.write_text(json.dumps(x,ensure_ascii=False,indent=1),encoding='utf8');os.replace(t,p)
def get(name,default={}):
 p=S/name;return json.loads(p.read_bytes()) if p.exists() else default
def live():
 try:
  with socket.create_connection(('127.0.0.1',get('live.json')['port']),timeout=.6) as c:return c.recv(128).decode()==get('live.json')['id']
 except Exception:return False
if not __debug__:raise RuntimeError('assertions required')
if a.action in ['Status','Report']:
 obj=get('state.json');report={'live':live(),'pid':get('live.json').get('pid'),'steps':{k:v.get('status') for k,v in obj.items()},'monitor':get('monitor.json'),'passed':get('receipt.json').get('passed')}
 if a.action=='Report' and not report['live']:save('report.json',report)
 print(json.dumps(report,ensure_ascii=False));sys.exit()
if live():raise RuntimeError('queue active')
# Bind an exclusive loopback listener; no command input is accepted.
sock=socket.socket();sock.bind(('127.0.0.1',0));sock.listen(3);nonce=os.urandom(12).hex()
save('live.json',{'id':nonce,'pid':os.getpid(),'port':sock.getsockname()[1]})
def serve():
 while True:
  c,_=sock.accept()
  with c:c.sendall(nonce.encode())
threading.Thread(target=serve,daemon=True).start()
def monitor():
 info={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'free_bytes':shutil.disk_usage(S).free}
 if os.name=='nt':
  import ctypes
  a=(ctypes.c_ulonglong*8)();a[0]=64
  if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(a)):info['available_ram']=a[2]
 try:info['gpu_mib_used_util_percent']=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],timeout=4,stderr=subprocess.DEVNULL).decode().strip()
 except Exception:pass
 save('monitor.json',info)
pin=json.loads(a.pin.read_bytes());errors=[];adapt={}
# Accept only a byte-exact match to a pinned digest. Normalize in a private staging tree if needed.
for path,sha in pin.items():
 p=R/path
 if not p.is_file():errors.append(path);continue
 if digest(p)!=sha:
  if p.suffix not in ('.csv','.json','.py','.txt'):errors.append(path);continue
  raw=p.read_bytes().replace(b'\r\n',b'\n')
  choices=[v for v in (raw,raw.replace(b'\n',b'\r\n')) if hashlib.sha256(v).hexdigest()==sha]
  if not choices:errors.append(path)
  else:adapt[path]=choices[0]
if errors:save('input-mismatch.json',errors);raise RuntimeError('input mismatch: '+str(errors[:3]))
if adapt:
 staging=S/('inputs-'+digest(a.pin)[:12]);staging.mkdir(exist_ok=True)
 for path,sha in pin.items():
  dst=staging/path;dst.parent.mkdir(parents=True,exist_ok=True)
  if not dst.is_file() or digest(dst)!=sha:dst.write_bytes(adapt[path] if path in adapt else (R/path).read_bytes())
  assert digest(dst)==sha
 R=staging
save('normalized.json',list(adapt))
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
def script(code):return R/'runs'/('QARC-NEXT-'+code)
base=a.baseline.resolve() if a.baseline else S/'baseline.csv'
if a.full:
 if not base.exists():
  url='https://raw.githubusercontent.com/Deep-FlowQuiet/CASM/dfa52ae267cc1b1599f05e4836398f72c62e552c/paper-MAKE-E-L0/audit/round2/Audit-Baseline-SHA256.csv'
  try:
   with urllib.request.urlopen(url,timeout=30) as res:data=res.read()
   assert hashlib.sha256(data).hexdigest()=='69c4302c5a6feed5779a1a93f2cd205c732e06e0b040e3441cf1e8c630072a38'
   base.write_bytes(data)
  except Exception as e:save('source-error.json',dict(type=type(e).__name__))
tasks={'audio':[script('036/verify.py')],'sonyc':[script('037/verify.py')],'algorithm':[script('040/verify.py')],'statistics':[H/'audit.py',R],'statistics4':[H/'audit.py',R]}
if a.full:tasks.update(F=[R/'runs/QARC-LONG-002/F/verify.py'],original=[script('032/replay.py'),S/'031'],independent=[script('032/second.py'),base,S/'second.json'])
def state_sig():
 return hashlib.sha256((' '.join([digest(a.pin),digest(H/'audit.py'),digest(Path(__file__)),sys.version,sys.executable,str(a.full),digest(base) if a.full and base.is_file() else ''])).encode()).hexdigest()
sig=state_sig();state=get('state.json');begin=time.time()
import numpy,scipy
sig+=numpy.__version__+'_'+scipy.__version__
save('receipt.json',dict(passed=False,started=begin));monitor()
for name,cmd in tasks.items():
 last=state.get(name,{})
 if a.action!='Verify' and last.get('status')=='PASS' and last.get('signature')==sig and all((S/k).exists() and digest(S/k)==v for k,v in last['artifacts'].items()):continue
 for attempt in range(2):
  stamp=time.time_ns();log=S/f'{name}-{stamp}.log'
  work=S/str(stamp);work.mkdir();cmd=list(cmd)
  if name=='original':cmd[1]=work
  if name=='independent':cmd[2]=work/'second.json'
  state[name]=dict(status='RUNNING',signature=sig,start=stamp,log=log.name);save('state.json',state)
  t=time.perf_counter();rc=1;bad=None
  try:
   if name in ('original','independent'):
    if not base.exists() or digest(base)!='69c4302c5a6feed5779a1a93f2cd205c732e06e0b040e3441cf1e8c630072a38':raise RuntimeError('A0 unavailable or wrong bytes')
    if name=='original':shutil.copyfile(base,work/'baseline.csv')
   with log.open('wb') as stream:
    cp=subprocess.Popen([sys.executable,'-I','-B',*cmd],stdout=stream,stderr=subprocess.STDOUT,cwd=R,env={**env,'OPENBLAS_NUM_THREADS':'4' if name=='statistics4' else '1'})
    while cp.poll() is None:
     try:cp.wait(timeout=10)
     except subprocess.TimeoutExpired:monitor()
    rc=cp.returncode
   if rc:raise RuntimeError('exit '+str(rc))
   if name=='original':
    c=json.loads((work/'replay-check.json').read_bytes());assert c['fields']==1055 and not c['differences']
   if name=='independent':
    c=json.loads((work/'second.json').read_bytes());d=json.loads(script('032/second.json').read_bytes());assert c.pop('max_error')<1e-12;d.pop('max_error');assert c==d
   if name=='statistics4' and state.get('statistics',{}).get('status')=='PASS':
    b=json.loads((S/state['statistics']['log']).read_bytes());c=json.loads(log.read_bytes());b.pop('threads');c.pop('threads');assert b==c
  except Exception as e:bad=type(e).__name__+' '+str(e)[:200];rc=1
  if not log.exists():log.write_text(bad or 'Failed')
  state[name].update(status='PASS' if rc==0 else 'FAILED',error=bad,seconds=time.perf_counter()-t,artifacts={p.relative_to(S).as_posix():digest(p) for p in [log,*work.rglob('*')] if p.is_file()})
  save('state.json',state)
  with (S/'events.jsonl').open('a') as f:f.write(json.dumps([name,state[name]])+'\n')
  print(name,state[name]['status'],round(state[name]['seconds'],3),bad,flush=True)
  if not rc:break
monitor()
receipt=dict(line_endings_staged=list(adapt),passed=all(state[k]['status']=='PASS' for k in tasks),full=a.full,python=platform.python_version(),numpy=numpy.__version__,scipy=scipy.__version__,input_files=len(pin),pin=digest(a.pin),jobs={k:{'status':state[k]['status'],'seconds':state[k]['seconds'],'stdout':(S/state[k]['log']).read_text(encoding='utf8',errors='replace')[:1800] if state[k]['status']=='PASS' else 'see local failures'} for k in tasks},elapsed=time.time()-begin)
save('receipt.json',receipt);sys.exit(0 if receipt['passed'] else 1)
