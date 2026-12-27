import sys,concurrent.futures,json,urllib.request,hashlib,time,collections,io
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from recover import R,H,meta,tgt,Image,compare,old,P
W=R.parent/'id-matched-v2';W.mkdir(exist_ok=True)
def get(i):
 row=json.loads((R/(i+'.json')).read_bytes());p=W/(i+'.json')
 if p.exists():
  prior=json.loads(p.read_bytes())
  if prior.get('exact') and hashlib.sha256(Path(prior['file']).read_bytes()).hexdigest()==prior['sha']:return prior
 if not row.get('exact'):
  url='https://live.staticflickr.com/'+'/'.join(meta[i]['OriginalURL'].split('/')[-2:])
  for source,link in [('original',url),('cvdf','https://open-images-dataset.s3.amazonaws.com/validation/'+i+'.jpg')]:
   if source=='cvdf' and (row['source']=='cvdf' or i in old and old[i]['source']=='cvdf'):continue
   try:
    with urllib.request.urlopen(link,timeout=15) as r:data=r.read(5000000)
    sha=hashlib.sha256(data).hexdigest()
    if sha!=tgt[i]['sha256']:row['errors'].append([source,'digest_mismatch','']);continue
    with Image.open(io.BytesIO(data)) as im:im.load();size=im.size
    out=W/(i+'.jpg');out.write_bytes(data)
    row.update(file=str(out),sha=sha,size=size,n=len(data),source=source,exact=True)
    if i in old:row['pixels']=compare(out,P/'images'/(i+'.jpg'))
    break
   except Exception as e:row['errors'].append([source,type(e).__name__,str(getattr(e,'code',''))])
 p.write_text(json.dumps(row),encoding='utf8')
 return row
if __name__=='__main__':
 start=time.time()
 with concurrent.futures.ThreadPoolExecutor(6) as pool:rows=list(pool.map(get,sorted(meta)))
 z=dict(n=len(rows),exact=sum(r['exact'] for r in rows),same193=sum(r['exact'] and r['overlap'] for r in rows),sources=collections.Counter(x['source'] for x in rows),failures=collections.Counter(str(e) for x in rows for e in x['errors']),seconds=time.time()-start)
 print(z);(H/'alternate.json').write_text(json.dumps(z,indent=2),encoding='utf8')
