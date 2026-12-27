"""Retry the original upstream live_urls original-size fallback after the previous 429 cool-down."""
import sys,time,urllib.request,json,csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from recover import D,H,sha,save,examine
cache=D/'canonical';cache.mkdir(exist_ok=True);rows=[]
for p in sorted(D.glob('*.json')):
 z=json.loads(p.read_bytes());i=z['id'];r=z['public'];dst=cache/p.name
 if dst.exists():rows.append(json.loads(dst.read_bytes()));continue
 if (D/(i+'.jpg')).exists():continue
 if '429' not in r['previous']:continue
 url='https://live.staticflickr.com/'+'/'.join(z['original'].split('/')[-2:])
 v=dict(key=r['key'],status='',metadata=[])
 time.sleep(6)
 try:
  with urllib.request.urlopen(url,timeout=18) as f:blob=f.read(32000000)
  v['metadata']=examine(blob);v['status']='different'
  if sha(blob)==r['target_sha']:
   assert len(blob)==int(r['target_bytes']);v['status']='exact';(D/(i+'.jpg')).write_bytes(blob)
 except Exception as e:
  v['status']=type(e).__name__+str(getattr(e,'code',''))
  if getattr(e,'code',0)==429:
   print('HTTP 429 stop',r['key'],e.headers.get('Retry-After'));break
 dst.write_text(json.dumps(v));rows.append(v)
 if len(rows)%10==0:print(len(rows),sum(x['status']=='exact' for x in rows),flush=True)
if rows:save(H/('canonical-%03d.csv'%len(rows)),rows)
print('end',len(rows),sum(x['status']=='exact' for x in rows))
