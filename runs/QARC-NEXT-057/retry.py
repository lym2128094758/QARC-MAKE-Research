"""Single worker, respect HTTP 429 and Retry-After. Never replace earlier observations."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from recover import *
import email.utils,datetime
C=D/'recheck';C.mkdir(exist_ok=True)
def delay(h):
 try:return max(90,int(h))
 except Exception:
  try:return max(90,email.utils.parsedate_to_datetime(h).timestamp()-time.time())
  except Exception:return 120
time.sleep(1)
rows=[]
for p in sorted(D.glob('*.json')):
 v=json.loads(p.read_bytes());r=v['public'];i=v['id']
 if r['exact']:continue
 u=v['original'].replace('http://','https://')
 link='https://live.staticflickr.com/'+'/'.join(u.split('/')[-2:])
 urls=([u] if r['historical_origin']=='HTTPError429' else [])
 for j,url in enumerate(urls):
  dest=C/(i+'-'+str(j)+'.json')
  if dest.exists():z=json.loads(dest.read_bytes());rows.append(z)
  else:
   z=dict(key=r['key'],source='metadata' if url==u else 'live',result='missing',data=[],time=time.time())
   for trial in range(2):
    time.sleep(3)
    try:
     with urllib.request.urlopen(url,timeout=14) as f:b=f.read(32*1024*1024)
     z['data']=examine(b);z['result']='exact' if sha(b)==r['target_sha'] else 'different'
     if z['result']=='exact':
      assert len(b)==int(r['target_bytes']);(D/(i+'.jpg')).write_bytes(b)
     break
    except Exception as e:
     z['result']=type(e).__name__+str(getattr(e,'code',''))
     if getattr(e,'code',None)==429:
      pause=delay(e.headers.get('Retry-After'));print('rate limit, wait',pause,r['key'],flush=True);time.sleep(pause);
      if trial==1:raise RuntimeError("persistent rate limit; resume later")
     else:break
   dest.write_text(json.dumps(z));rows.append(z)
  if z['result']=='exact':break
 if urls and len(rows)%10<2:print(len(rows),collections.Counter(z['result'] for z in rows),flush=True)
save(H/'image-retry.csv',rows)
print('done',len(rows),collections.Counter(z['result'] for z in rows))
