"""Download published annotation subset only. No private identifiers in logs."""
from pathlib import Path
import hashlib,json,sys,time,shutil,subprocess,concurrent.futures
A=Path(sys.argv[1]);A.mkdir(parents=True,exist_ok=True)
def digest(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'md5').hexdigest()
def get(n):
 p=A/n
 for i in range(4):
  if p.exists() and p.stat().st_size==info[n]['size']:
   assert 'md5:'+digest(p)==info[n]['checksum']
   print(n,'md5-pass',p.stat().st_size,flush=True);return
  assert shutil.disk_usage(A).free>6*2**30
  t=time.monotonic()
  route=info[n]['links']['self'] if i%2 else 'https://zenodo.org/records/8047850/files/'+n+'?download=1'
  r=subprocess.run(['curl.exe' if sys.platform=='win32' else 'curl','-fsSL','-C','-','--connect-timeout','20','--max-time','1800','--speed-limit','4096','--speed-time','100','-w','%{http_code} %{size_download} %{speed_download}',route,'-o',p],capture_output=True,text=True)
  print(n,i,r.returncode,r.stdout,round(time.monotonic()-t,2),r.stderr[:100],flush=True)
  if p.exists() and p.stat().st_size==info[n]['size']:
   assert 'md5:'+digest(p)==info[n]['checksum']
   print(n,'md5-pass',p.stat().st_size,flush=True);return
  time.sleep(3)
 raise RuntimeError(n)
z=A/'zen.json'
if not z.exists():
 import urllib.request
 urllib.request.urlretrieve('https://zenodo.org/api/records/8047850',z)
info={r['key']:r for r in json.loads(z.read_bytes())['files']}
with concurrent.futures.ThreadPoolExecutor(3) as pool:list(pool.map(get,['annotated_recordings.zip','files.csv','metadata.csv','annotations.csv','partial_annotations.csv']))
