"""One-off Windows scheduling hand-off for an already running TWO-part fetch.
Only the matching downloader we own is paused. Its curl children continue writing 01/02.
No concurrent writer touches any later file. Do not re-run on a new queue.
"""
import sys,time,subprocess,shutil,hashlib,json,concurrent.futures,os
from pathlib import Path
if not __debug__:raise RuntimeError('assertions required')
H=Path(__file__).resolve().parent
A=Path(sys.argv[1]);sys.path.insert(0,str(A/'deps'))
import psutil
plan=json.loads((H/'independent-plan.json').read_bytes())
worker=psutil.Process(int(sys.argv[2]))
parent=int(sys.argv[3])
def validate():
    cmd=worker.cmdline()
    assert worker.ppid()==parent and Path(cmd[-2]).as_posix().endswith('QARC-NEXT-053/audio/fetch.py')
    assert Path(cmd[-1]).resolve()==A.resolve()
validate()
kids=worker.children()
assert len(kids)==2 and all(p.name().lower()=='curl.exe' for p in kids)
assert {p.cmdline()[-1] for p in kids}=={plan['source']+'/files/labelled.z0'+i+'?download=1' for i in ('1','2')}
def md5(f):
    with f.open('rb') as stream:return hashlib.file_digest(stream,'md5').hexdigest()
def get(name):
    final=A/name
    temp=A/(name+'.prefetch')
    assert not final.exists() and not temp.exists()
    if shutil.disk_usage(A).free < 12*2**30:raise RuntimeError('reserve')
    url=plan['source']+'/files/'+name+'?download=1'
    start=time.perf_counter()
    print('public file request',name,flush=True)
    p=subprocess.run(['curl.exe','-fLsS','--connect-timeout','15','--max-time','4200','--speed-time','120','--speed-limit','16384',
                   '-o',str(temp),'-w','%{http_code} %{size_download} %{speed_download}',url],capture_output=True,text=True,timeout=4230)
    print('result',name,p.returncode,p.stdout,p.stderr[:140],round(time.perf_counter()-start,2),flush=True)
    if not p.returncode and md5(temp)==plan['md5'][name]:
        os.rename(temp,final)
        print('promoted after official MD5',name,flush=True)
    elif p.returncode==28 and temp.is_file() and temp.stat().st_size and not final.exists():
        # Preserve a transfer checkpoint only. The original fetcher must resume
        # and check the official MD5 before any media can be used.
        os.rename(temp,final)
        print('partial bytes only, mandatory MD5 pending',name,flush=True)
worker.suspend()
try:
    print('suspended only verified dispatch parent',worker.pid,'curl PIDs',[p.pid for p in kids],flush=True)
    assert not any((A/f).exists() for f in ['labelled.z03','labelled.z04','labelled.zip'])
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        tasks=[ex.submit(get,n) for n in ('labelled.z03','labelled.z04')]
        # Keep at most four network transfers. Do not split or duplicate requests.
        while all(p.is_running() for p in kids) and all(not f.done() for f in tasks):time.sleep(10)
        tasks.append(ex.submit(get,'labelled.zip'))
        for f in tasks:f.result()
finally:
    worker.resume()
    print('normal dispatch resumed',flush=True)
