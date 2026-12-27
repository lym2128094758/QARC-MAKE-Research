"""Download public SINGA:PURA assets only. Check official MD5 before any use."""
import json,sys,hashlib,subprocess,shutil,time,concurrent.futures
from pathlib import Path
H=Path(__file__).resolve().parent
A=Path(sys.argv[1])
A.mkdir(exist_ok=True,parents=True)
plan=json.loads((H/'independent-plan.json').read_bytes())
if not __debug__: raise RuntimeError('assertions required')
def retrieve(pair):
    key,h=pair
    path=A/key
    def valid():
        if not path.exists():return False
        with path.open('rb') as f:return hashlib.file_digest(f,'md5').hexdigest()==h
    if valid():
        print('cached',key,h,flush=True);return True
    for i in range(1,4):
        if shutil.disk_usage(A).free < 11*2**30:raise RuntimeError('reserve')
        url=plan['source']+'/files/'+key+'?download=1'
        req=['curl.exe','-fLsS','--connect-timeout','15','--max-time','1500','--speed-limit','8192','--speed-time','60','-C','-','-o',str(path),'-w','%{http_code} %{size_download} %{speed_download}',url]
        start=time.perf_counter()
        p=subprocess.run(req,capture_output=True,text=True)
        print('transfer',key,i,p.returncode,p.stdout,p.stderr[:120],round(time.perf_counter()-start,2),flush=True)
        if valid():
            print('verified',key,h,flush=True);return True
        if path.exists() and p.returncode in [0,33] and path.stat().st_size:
            # Never silently discard corrupted bytes.
            path.rename(A/(key+'.failed.'+str(time.time_ns())))
        time.sleep(i*2)
    return False
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
    passed=list(ex.map(retrieve,plan['md5'].items()))
if not all(passed):raise SystemExit(2)
