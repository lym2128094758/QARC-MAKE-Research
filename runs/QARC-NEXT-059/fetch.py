"""Validation-only auxiliary public tables. Never download official test assets."""
from pathlib import Path
import json,os,subprocess,csv,time,hashlib,concurrent.futures
H=Path(__file__).resolve().parent; A=Path(os.getenv('QARC_ASSETS','E:/QARC-Research-Assets')); D=A/'QARC-056-065/labels';D.mkdir(exist_ok=True,parents=True)
url='https://storage.googleapis.com/openimages/'
urls={'vrd.csv':url+'v6/oidv6-validation-annotations-vrd.csv','oi6.csv':url+'v6/oidv6-class-descriptions.csv','source.html':'https://google.github.io/localized-narratives/'}
urls.update({s+'.jsonl':'https://storage.googleapis.com/localized-narratives/annotations/'+s+'_captions.jsonl' for s in ('open_images_validation','coco_val')})
def get(k):
 p=D/k;tmp=p.with_suffix('.part');u=urls[k]
 if p.exists():return
 t=time.monotonic()
 proc=subprocess.run(['curl.exe','-fsSL','--max-time','240','--retry','1','--connect-timeout','12',u,'-o',str(tmp),'-w','%{http_code}'],capture_output=True)
 if proc.returncode==0:tmp.replace(p)
 rec=dict(key=k,url=u,code=proc.returncode,status=proc.stdout.decode(),elapsed=round(time.monotonic()-t,2),bytes=p.stat().st_size if p.exists() else 0,sha256=hashlib.file_digest(p.open('rb'),'sha256').hexdigest() if p.exists() else None)
 print(rec,flush=True)
 with (H/'fetch.jsonl').open('a') as f:f.write(json.dumps(rec)+'\n')
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(3) as ex:list(ex.map(get,urls))