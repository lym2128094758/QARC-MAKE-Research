"""Check the complete public validation inventory, same-ID files and historical original URLs. No mapping exported."""
from pathlib import Path
import csv,io,hashlib,json,collections,concurrent.futures,urllib.request,urllib.parse,os,time,itertools
from PIL import Image,JpegImagePlugin
H=Path(__file__).resolve().parent;A=Path(os.getenv('QARC_ASSETS','E:/QARC-Research-Assets'));B=A/'QARC-056-065';P=A/'QARC-032-042'
D=B/'recovery';D.mkdir(exist_ok=True)
def read(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def sha(b):return hashlib.sha256(b).hexdigest()
def save(p,rows):
 with p.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
base=read(P/'baseline.csv');targets={Path(x['path']).name:x for x in base if x['scope'] in ('input','primary_sample_metadata_or_output')}
images={Path(x['path']).stem:x for x in base if x['scope']=='primary_sample_image'}
missing={r['asset'] for r in read(H.parent/'QARC-NEXT-038/scan.csv') if r['status']=='missing'}
assert (len(targets),len(missing),len(images))==(24,17,3000)
source=P/'A0/papers/validation-images-with-rotation.full.csv'
def prefix():
 f=targets['validation-images-with-rotation.csv'];v=source.read_bytes()[:int(f['size_bytes'])]
 assert sha(v)==f['sha256'];(D/'validation-images-with-rotation.csv').write_bytes(v)
 print('EXACT_BYTES',len(v),sha(v),'final newline',v.endswith(b'\n'),'final fields',len(list(csv.reader(io.StringIO(v.decode())))[-1]))
def selection():
 # Downstream download status is not in the ranking. Probe documented common status assumptions, no claimed history.
 orig=read(P/'A0/openimages_sample3000/candidate_rankings_41620.csv')
 rows=sorted([r for r in orig if r['ImageID'] in images],key=lambda r:(r['stratum'],int(r['candidate_rank'])))
 assert len(rows)==len({r['ImageID'] for r in rows})==3000
 target=targets['selected_3000.csv'];trials=[]
 for status in ['ok','exists','reused_old']:
  for mode in ['original','reserve']:
   f=io.StringIO(newline='');w=csv.writer(f);w.writerow(['ImageID','stratum','candidate_rank','first_pass_selected','download_status','used_after_failure'])
   for x in rows:w.writerow([x['ImageID'],x['stratum'],x['candidate_rank'],x['first_pass_selected'],status,int(mode=='reserve' and x['first_pass_selected']=='0')])
   blob=f.getvalue().encode();match=sha(blob)==target['sha256'];trials.append([status,mode,len(blob),sha(blob),match])
   if match:(D/'selected_3000.csv').write_bytes(blob)
 (H/'selection.json').write_text(json.dumps(dict(rows=len(rows),trials=trials,order=sha(','.join(x['ImageID'] for x in rows).encode())),indent=1))
def examine(b):
 with Image.open(io.BytesIO(b)) as im:
  return [len(b),sha(b),im.width,im.height,im.format,int(bool(im.info.get('progressive'))),JpegImagePlugin.get_sampling(im) if im.format=='JPEG' else None,len(im.getexif()),im.getexif().get(274),sha(str(getattr(im,'quantization',None)).encode())]
def recover(i):
 z=json.loads((P/'id-matched-v2'/(i+'.json')).read_bytes());f=images[i];path=D/(i+'.json');m=meta[i];key=sha(('restore:'+i).encode())[:20]
 if path.exists():return json.loads(path.read_bytes())['public']
 v=Path(z['file']).read_bytes();assert sha(v)==z['sha']
 row=dict(key=key,target_bytes=f['size_bytes'],target_sha=f['sha256'],candidate=z['source'],rotation=m['Rotation'],original_size=m['OriginalSize'],thumb_known=bool(m['Thumbnail300KURL']),previous=json.dumps(z['errors']),exact=False)
 row.update(dict(zip(('size','sha','width','height','format','progressive','subsampling','exif_count','orientation','quantization_sha'),examine(v))))
 url=m['OriginalURL'].replace('http://','https://');host=urllib.parse.urlsplit(url).hostname or ''
 assert 'creativecommons.org/licenses/by/2.0' in m['License']
 row['historical_origin']='not eligible';row['origin_meta']=''
 if host.endswith('.staticflickr.com') and host!='live.staticflickr.com':
  try:
   with urllib.request.urlopen(url,timeout=12) as g:b=g.read(32*1024*1024)
   row['origin_meta']=json.dumps(examine(b));row['exact']=sha(b)==f['sha256']
   row['historical_origin']='exact' if row['exact'] else 'different'
   if row['exact']:(D/(i+'.jpg')).write_bytes(b)
  except Exception as e:row['historical_origin']=type(e).__name__+str(getattr(e,'code',''))
 path.write_text(json.dumps(dict(public=row,id=i,path=z['file'],original=m['OriginalURL'],thumbnail=m['Thumbnail300KURL'])));return row
if __name__=='__main__':
 prefix();selection()
 meta={x['ImageID']:x for x in read(source) if x['ImageID'] in images}
 todo=[]
 for i,x in images.items():
  z=json.loads((P/'id-matched-v2'/(i+'.json')).read_bytes());b=Path(z['file']).read_bytes();assert sha(b)==z['sha']
  if sha(b)!=x['sha256']:todo.append(i)
 assert len(todo)==175
 with concurrent.futures.ThreadPoolExecutor(5) as pool:rows=list(pool.map(recover,todo))
 save(H/'image-audit.csv',rows)
 print(len(rows),collections.Counter(z['historical_origin'] for z in rows),sum(x['exact'] for x in rows))
