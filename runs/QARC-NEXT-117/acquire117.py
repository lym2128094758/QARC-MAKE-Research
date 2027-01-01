"""Download the frozen 512 validation images. No test IDs are accepted."""
import csv,hashlib,json,time,urllib.request,concurrent.futures,sys
from pathlib import Path
from PIL import Image
from io import BytesIO
D=Path(__file__).resolve().parent
import os
OUT=Path(os.getenv('QARC_ASSETS','E:/QARC-Research-Assets'))/'NEXT117/media';OUT.mkdir(parents=True,exist_ok=True)
LOCK=json.loads((D/'visual-lock.json').read_text(encoding='utf8'));assert LOCK['test_split_touched'] is False
rows=list(csv.DictReader((D/'visual-queue-raw512.csv').open(encoding='utf8')))
def dhash(b):
 im=Image.open(BytesIO(b)).convert('L').resize((9,8)); bits=0
 for y in range(8):
  for x in range(8):bits=(bits<<1)|(im.getpixel((x,y))>im.getpixel((x+1,y)))
 return f'{bits:016x}'
def one(r):
 p=OUT/(r['image_id']+'.jpg')
 if p.exists(): b=p.read_bytes();return {'rank':int(r['rank']),'id':r['image_id'],'status':'cached','sha256':hashlib.sha256(b).hexdigest(),'bytes':len(b),'dhash':dhash(b)}
 err=[]
 for u in [r['primary_url'],r['thumbnail_url']]:
  if not u:continue
  try:
   req=urllib.request.Request(u,headers={'User-Agent':'QARC-NEXT-117 research acquisition'})
   with urllib.request.urlopen(req,timeout=30) as f:b=f.read()
   if len(b)<1000:raise ValueError('short response')
   Image.open(BytesIO(b)).verify();p.write_bytes(b)
   return {'rank':int(r['rank']),'id':r['image_id'],'status':'downloaded','sha256':hashlib.sha256(b).hexdigest(),'bytes':len(b),'dhash':dhash(b),'url':u}
  except Exception as e:err.append(type(e).__name__+':'+str(e)[:120])
 return {'rank':int(r['rank']),'id':r['image_id'],'status':'failed','errors':err}
start=time.time();out=[]
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
 for n,x in enumerate(ex.map(one,rows),1):
  out.append(x)
  if n%32==0: print(n, sum(y['status'] in ('downloaded','cached') for y in out),round(time.time()-start,1),flush=True)
(OUT.parent/'replay-ledger.json').write_text(json.dumps(sorted(out,key=lambda x:x['rank']),indent=2),encoding='utf8')
from collections import Counter
print(Counter(x['status'] for x in out))
