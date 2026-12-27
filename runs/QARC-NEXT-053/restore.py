"""Search previously untested official metadata URLs, Git trees and candidate object sizes. No redistribution."""
import csv,os,subprocess,json,hashlib,urllib.request,collections,time,concurrent.futures,sys
from pathlib import Path
H=Path(__file__).resolve().parent;A=Path('E:/QARC-Research-Assets');B=A/'QARC-044-055';P=A/'QARC-032-042';G=B/'retrieval';G.mkdir(exist_ok=True)
def sha(b):return hashlib.sha256(b).hexdigest()
def read(p):return csv.DictReader(p.open(encoding='utf-8-sig'))
targets={Path(x['path']).name:x for x in read(P/'baseline.csv')}
miss={x['asset'] for x in read(H.parent/'QARC-NEXT-038/scan.csv') if x['status']=='missing'}
meta={x['ImageID']:x for x in read(A/'public-rebuild-v1/papers/validation-images-with-rotation.full.csv')}
def get(p):
 v=json.loads(p.read_bytes());key=v['id'];dest=G/p.name
 if dest.exists():return json.loads(dest.read_bytes())
 target=targets[key+'.jpg'];r=meta[key]
 assert 'creativecommons.org/licenses/by/2.0' in r['License']
 url=r['Thumbnail300KURL']
 record=dict(key=sha(('restore:'+key).encode())[:20],same_size=v['n']==int(target['size_bytes']),prior=v['source'],exact=False)
 if '.staticflickr.com/' not in url:
  record['result']='no metadata thumbnail';dest.write_text(json.dumps(record));return record
 try:
  with urllib.request.urlopen(url.replace('http://','https://'),timeout=9) as f:data=f.read(5000000)
  record.update(result='new_bytes' if sha(data)!=v['sha'] else 'prior_bytes',exact=sha(data)==target['sha256'])
  if record['exact']:(G/(key+'.jpg')).write_bytes(data)
 except Exception as e:record['result']=type(e).__name__+str(getattr(e,'code',''))
 dest.write_text(json.dumps(record));return record
def run():
 files=[p for p in (P/'id-matched-v2').glob('*.json') if not json.loads(p.read_bytes())['exact']]
 assert len(files)==175 and len(miss)==17
 rows=[];scan=[]
 with concurrent.futures.ThreadPoolExecutor(4) as pool:
  for x in pool.map(get,files):
   rows.append(x)
   if len(rows)%25==0:print(len(rows),collections.Counter(x['result'] for x in rows),flush=True)
 # New source tree by blob hash, old bare research mirror, independent branch: skip all test objects.
 for repo in [B/'upstream',Path('E:/QCRA/.qarc_sync'),H.parents[1]]:
  def git(*cmd):return subprocess.check_output(['git','-C',str(repo),*cmd],stderr=subprocess.PIPE)
  paths=git('ls-tree','-rl','HEAD').decode(errors='replace').splitlines() if repo!=B/'upstream' else git('ls-tree','-r','HEAD').decode(errors='replace').splitlines()
  matches=[]
  for line in paths:
   if '\t' not in line:continue
   info,path=line.split('\t',1)
   if 'NEXT-007/' in path or 'test' in path.lower() or 'legacy' in path.lower():continue
   name=Path(path).name
   for t in miss:
    if name!=t and not (repo!=B/'upstream' and targets[t]['size_bytes']==info.split()[-1] and Path(t).suffix==Path(name).suffix):continue
    try:blob=git('cat-file','blob',info.split()[2]);matches.append([t,sha(blob)==targets[t]['sha256']])
    except Exception:matches.append([t,'unavailable'])
  scan.append(dict(rev=git('rev-parse','HEAD').decode().strip(),examined=len(paths),matches=matches))
 out=dict(attempts=rows,exact=sum(x['exact'] for x in rows),scans=scan,missing=sorted(miss))
 (H/'retrieval.json').write_text(json.dumps(out,indent=1));print(out['exact'],scan)
if __name__=='__main__':run()
