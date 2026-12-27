"""Recover only CC-BY validation media from upstream metadata. Local receipts only."""
import sys,os,hashlib,csv,time,json,re,io,urllib.request,concurrent.futures,collections,threading
from pathlib import Path
from PIL import Image,ImageOps
import numpy as np
H=Path(__file__).resolve().parent;A=Path(sys.argv[1]);R=A/'id-matched-v1';R.mkdir(exist_ok=True);P=A.parent/'public-rebuild-v1'
def read(p):return csv.DictReader(p.open(encoding='utf-8-sig'))
assert hashlib.sha256((A/'baseline.csv').read_bytes()).hexdigest()=='69c4302c5a6feed5779a1a93f2cd205c732e06e0b040e3441cf1e8c630072a38'
tgt={Path(x['path']).stem:x for x in read(A/'baseline.csv') if x['scope']=='primary_sample_image'}
meta={r['ImageID']:r for r in read(P/'papers/validation-images-with-rotation.full.csv') if r['ImageID'] in tgt}
assert len(meta)==len(tgt)==3000
old={r['ImageID']:r for r in read(H.parent/'QARC-NEXT-002/evidence/images.csv')}
def compare(left,right):
 with Image.open(left) as a, Image.open(right) as b:
  x,y=[np.asarray(ImageOps.exif_transpose(z).convert('RGB').resize((64,64)),float) for z in (a,b)]
  dist=[np.abs(np.rot90(x,k)-y).mean() for k in range(4)]
  return [list(a.size),list(b.size),round(dist[0],3),int(np.argmin(dist)),round(min(dist),3),a.quantization==b.quantization if hasattr(a,'quantization') and hasattr(b,'quantization') else None]
def one(i):
 receipt=R/(i+'.json');dst=R/(i+'.jpg');local=P/'images'/(i+'.jpg')
 if receipt.exists():
  rec=json.loads(receipt.read_bytes())
  if rec.get('sha') and hashlib.sha256(Path(rec['file']).read_bytes()).hexdigest()==rec['sha']:return rec
 rec=dict(id=i,overlap=i in old,errors=[],source='failed')
 row=meta[i];expected=tgt[i]['sha256']
 if row['License'].rstrip('/') not in ['https://creativecommons.org/licenses/by/2.0','http://creativecommons.org/licenses/by/2.0']:return dict(rec,source='license')
 thumb='https://live.staticflickr.com/'+'/'.join(row['Thumbnail300KURL'].split('/')[-2:])
 urls=[('thumb',thumb),('cvdf','https://open-images-dataset.s3.amazonaws.com/validation/'+i+'.jpg')]
 if i in old:
  assert hashlib.sha256(local.read_bytes()).hexdigest()==old[i]['sha256']
  urls=[('local',None)] if old[i]['sha256']==expected else [urls[0],('local',None)]
 for kind,url in urls:
  try:
   if url:
    with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'QARC-validation-recovery/1.0'}),timeout=12) as f:data=f.read(5000000)
   else:data=local.read_bytes()
   with Image.open(io.BytesIO(data)) as im:
    assert im.format=='JPEG' and im.width*im.height<=25000000
    size=im.size;im.load()
   digest=hashlib.sha256(data).hexdigest()
   if url and i in old and digest!=expected:rec['nonmatching_thumb']=digest;continue
   if url:dst.write_bytes(data)
   path=dst if url else local
   rec.update(sha=digest,source=kind,file=str(path),exact=digest==expected,size=size,n=len(data))
   if i in old and digest==expected:rec['pixels']=compare(path,local)
   break
  except Exception as e:rec['errors'].append([kind,type(e).__name__,str(getattr(e,'code',''))])
 receipt.write_text(json.dumps(rec),encoding='utf8')
 return rec
if __name__=='__main__':
 start=time.time();entries=[]
 ids=sorted(meta,key=lambda i:(i not in old,i))
 with concurrent.futures.ThreadPoolExecutor(8) as ex:
  for row in ex.map(one,ids):
   entries.append(row)
   if len(entries)%50==0:print(len(entries),collections.Counter(r['source'] for r in entries),sum(bool(r.get('exact')) for r in entries),round(time.time()-start,2),flush=True)
 def stats(v):
  hits=[r for r in v if r.get('exact')]; pairs=[r['pixels'] for r in hits if r['overlap']]
  return dict(n=len(v),recovered=sum('sha' in r for r in v),sources=dict(collections.Counter(r['source'] for r in v)),exact=len(hits),errors=dict(collections.Counter(str(e) for r in v for e in r['errors'])),different_dimensions=sum(z[0]!=z[1] for z in pairs),different_quantizers=sum(z[5]==False for z in pairs),best_nonzero_rotation=sum(z[3]!=0 for z in pairs),paired_exact=len(pairs),median_mae64=float(np.median([z[2] for z in pairs])) if pairs else None)
 out=dict(version='ID-matched reconstruction v1',seconds=time.time()-start,all=stats(entries),overlap=stats([r for r in entries if r['overlap']]),other=stats([r for r in entries if not r['overlap']]))
 (H/'recovery.json').write_text(json.dumps(out,indent=2),encoding='utf8')
 print(out)
