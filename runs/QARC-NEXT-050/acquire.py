"""Private data preparation, no test split. Failures and checkpoints are append-only per ID."""
import csv,sys,json,hashlib,io,urllib.request,concurrent.futures,time,zipfile,os,shutil,collections
from pathlib import Path
import numpy as np
from PIL import Image
H=Path(__file__).resolve().parent;A=Path(os.getenv('QARC_ASSETS','E:/QARC-Research-Assets'));B=A/'QARC-044-055';P=A/'public-rebuild-v1';C=A/'QARC-NEXT-007B'
def sha(x):return hashlib.sha256(x).hexdigest()
def read(p):return csv.DictReader(p.open(encoding='utf-8-sig'))
def plan(ds):
 if ds=='oi':
  excluded=set()
  for p in [P/'predictions/vit-full',A/'QARC-032-042/clip-v2',A/'QARC-NEXT-006/vit-full']:
   with np.load(p/'scores.npz') as z:excluded.update(z['ids'].tolist())
  rows={x['ImageID']:x for x in read(P/'papers/validation-images-with-rotation.full.csv') if x['ImageID'] not in excluded and x['License'].rstrip('/') in ('https://creativecommons.org/licenses/by/2.0','http://creativecommons.org/licenses/by/2.0')}
  n=[128,10000,3000]
 else:
  with zipfile.ZipFile(C/'source/annotations_trainval2017.zip') as z:
   with z.open('annotations/instances_train2017.json') as f:
    buf=b''
    while b'"annotations": [' not in buf:buf+=f.read(4<<20)
    data=json.loads(buf.split(b'"annotations": [')[0].rstrip().rstrip(b',')+b'}')
  rows={str(x['id']):x for x in data['images'] if x['license'] in (4,5)};n=[32,1000,500]
 keys=sorted(rows,key=lambda x:sha(('044-055-v1:'+ds+':'+x).encode()))
 assert len(keys)>=sum(n)
 root=B/ds;root.mkdir(exist_ok=True)
 out=[]
 for i,key in enumerate(keys[:sum(n)]):
  g='pilot' if i<n[0] else 'A' if i<sum(n[:2]) else 'B'
  m=rows[key]
  urls=['https://live.staticflickr.com/'+'/'.join(m['Thumbnail300KURL'].split('/')[-2:]),'https://open-images-dataset.s3.amazonaws.com/validation/'+key+'.jpg'] if ds=='oi' else ['https://images.cocodataset.org/train2017/'+m['file_name'],'https://s3.amazonaws.com/images.cocodataset.org/train2017/'+m['file_name']]
  out.append(dict(ds=ds,i=i,id=key,g=g,urls=urls,license=m.get('License',m.get('license'))))
 p=root/'plan.json';buf=json.dumps(out).encode()
 if p.exists():assert p.read_bytes()==buf
 else:p.write_bytes(buf)
 print(ds,len(rows),len(out),sha(buf),flush=True)
 return out
def dh(im):
 z=np.asarray(im.convert('L').resize((9,8),Image.Resampling.LANCZOS))
 return int.from_bytes(np.packbits(z[:,1:]>z[:,:-1]).tobytes(),'big')
def download(row):
 r=B/row['ds'];p=r/(str(row['i'])+'.json');dest=p.with_suffix('.jpg')
 if p.exists():
  old=json.loads(p.read_bytes())
  if not old.get('sha') or dest.exists() and sha(dest.read_bytes())==old['sha']:return old
 if shutil.disk_usage(B).free<5*2**30 or (B/'stop').exists():raise RuntimeError('disk/stop')
 res=dict(row,errors=[])
 for j in ([1,0] if row['ds']=='coco' and row['g']!='pilot' else [0,1]):
  url=row['urls'][j]
  try:
   with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'QARC-Research/1.0'}),timeout=9) as f:buf=f.read(6000000)
   with Image.open(io.BytesIO(buf)) as im:
    assert im.format=='JPEG' and im.width*im.height<=30000000;im.load();h=dh(im)
   dest.write_bytes(buf);res.update(sha=sha(buf),dhash=h,source=j,n=len(buf));break
  except Exception as e:res['errors'].append([type(e).__name__,getattr(e,'code',None)])
 tmp=p.with_suffix('.new');tmp.write_text(json.dumps(res));tmp.replace(p);return res
if __name__=='__main__':
 plans=[plan(d) for d in ['oi','coco']]
 for mode in sys.argv[1:]:
  start=time.time();cnt=collections.Counter()
  with concurrent.futures.ThreadPoolExecutor(24) as pool:
   todo=[x for p in plans for x in p if (x['g']=='pilot')==(mode=='pilot')]
   if mode!='pilot':todo.sort(key=lambda x:x['i']/(13128 if x['ds']=='oi' else 1532))
   for j,x in enumerate(pool.map(download,todo)):
    cnt[x['ds'],x.get('source','fail')]+=1
    if (j+1)%100==0 or j==len(todo)-1:print(mode,j+1,cnt,round(time.time()-start,2),flush=True)
