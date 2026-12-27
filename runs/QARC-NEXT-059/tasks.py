"""ID, bytes, image content and axis checks. Raw mappings never leave the private asset disk."""
from pathlib import Path
import os,sys,json,csv,hashlib,collections,zipfile,time,io,concurrent.futures,subprocess
from PIL import Image,ImageOps
import numpy as np
H=Path(__file__).resolve().parent;R=H.parent;A=Path(os.getenv('QARC_ASSETS','E:/QARC-Research-Assets'));D=A/'QARC-056-065/labels';P=A/'QARC-032-042/private';B=A/'QARC-044-055';O=A/'public-rebuild-v1/papers';C=A/'QARC-NEXT-007B'
def load(p):return json.loads(p.read_bytes())
def dump(p,data):p.write_text(json.dumps(data,ensure_ascii=False,indent=1),encoding='utf8')
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def key(s):return hashlib.sha256(s.encode()).hexdigest()
def rows(p):
 with p.open(encoding='utf-8-sig',newline='') as f:yield from csv.DictReader(f)
def write(p,data):
 with p.open('w',encoding='utf8',newline='') as f:
  w=csv.DictWriter(f,list(data[0]));w.writeheader();w.writerows(data)
def build():
 old=load(P/'crosswalk.json');axis=load(R/'QARC-NEXT-045/graphs.json')
 z={};aliases=collections.defaultdict(list)
 for x in old:
  if x['direct_label']!='':continue
  t=x['token'];d=x['dataset'];assert x['mid']==axis['old601' if d=='old' else d][0][x['q']]
  assert key('BLIND-033:'+x['version']+':'+x['image_id']+':'+x['mid'])[:24]==t
  if t in z:assert all(x[k]==z[t][k] for k in ('mid','image_id','name','sha256'))
  aliases[t].append(d);z[t]=dict(**x,group='history')
 assert len(z)==30 and set(z)==set(load(B/'active/key.json'))
 acq={r['key']:r for r in rows(R/'QARC-NEXT-050/acquisition.csv') if r['ds']=='oi' and r['group']=='A' and r['state']=='admit'}
 names={r['mid']:r['english'] for r in rows(R/'QARC-NEXT-049/glossary.csv')}
 plan=load(B/'oi/plan.json');coef=collections.defaultdict(dict)
 for row in rows(R/'QARC-NEXT-052/new-labels.csv'):
  if row['axis']!='old601':continue
  u=row['key'];q=int(row['node']);mid=axis['old601'][0][q];y=acq[u];i=int(y['rank']);iid=plan[i]['id']
  assert key('NEXT050:oi:'+iid)[:20]==u and plan[i]['g']=='A'
  t=key('natural-A-049:'+u+':'+mid);coef[row['rule']][t]=int(row['withdraw_diff'])
  z[t]=dict(token=t,group='natural',dataset='A',u=u,q=q,image_id=iid,mid=mid,name=names[mid],version='Open Images V4 validation',file=str(B/'oi'/f'{i}.jpg'),sha256=y['sha256'],direct_label='',source=y['source'])
  aliases[t]=['old601']
 assert len(z)==373 and list(map(len,[coef['score'],coef['gap'],coef['regret']]))==[341,10,2]
 assert len({('coco' if x['dataset']=='coco' else 'oi',x['image_id'],x['mid']) for x in z.values()})==373
 assert len({(x['sha256'],x['mid']) for x in z.values()})==373
 for t,x in z.items():
  x['axes']='+'.join(sorted(aliases[t]));x['opaque']=key('059-v1:'+t)[:20]
  assert sha(Path(x['file']))==x['sha256']
  with Image.open(x['file']) as im:
   pic=ImageOps.exif_transpose(im).convert('RGB');x['width'],x['height']=pic.size
   x['pixel']=hashlib.sha256(pic.tobytes()).hexdigest()
 assert len({(x['pixel'],x['mid']) for x in z.values()})==373
 counts={}
 for attr in ('image_id','sha256','pixel','mid','name'):
  a,b=({x[attr] for x in z.values() if x['group']==g} for g in ('history','natural'))
  counts[attr]=dict(history=len(a),natural=len(b),overlap=len(a&b))
 dump(H/'dedup.json',dict(counts=counts,history_slots=sum(len(aliases[t]) for t,x in z.items() if x['group']=='history'),unique=373,main=len(coef['score']),axis_counts=collections.Counter(x['axes'] for x in z.values())))
 dump(D/'jobs.json',list(z.values()));dump(D/'coef.json',coef)
 print('tasks',len(z),counts,flush=True)
 return z
def quality(x):
 p=Path(x['file']);ox=x['opaque'];d=D/'assist';d.mkdir(exist_ok=True)
 row=dict(group=x['group'],key=ox,width=x['width'],height=x['height'],status='original',http='',new_w='',new_h='',mae='',accepted=0)
 if x['dataset']=='coco' or max(x['width'],x['height'])>=768 and min(x['width'],x['height'])>=320:return row
 out=d/(ox+'.jpg');tmp=out.with_suffix('.part')
 if not out.exists():
  url='https://open-images-dataset.s3.amazonaws.com/validation/'+x['image_id']+'.jpg'
  proc=subprocess.run(['curl.exe','-fsS','--connect-timeout','8','--max-time','35','--retry','1','--max-filesize','8000000','-o',str(tmp),url,'-w','%{http_code}'],capture_output=True)
  row['http']=proc.stdout.decode()
  if proc.returncode:row['status']='unavailable';return row
  tmp.replace(out)
 else:row['http']='cached'
 try:
  def pic(f):
   with Image.open(f) as im:return ImageOps.exif_transpose(im).convert('RGB')
  a=pic(p);b=pic(out);row.update(new_w=b.width,new_h=b.height)
  def small(im):return np.asarray(im.resize((64,64),Image.Resampling.LANCZOS),float)
  error=abs(small(a)-small(b)).mean();row['mae']=round(error,4)
  if b.width<=a.width or b.height<=a.height:row['status']='no_gain'
  elif abs((b.width/b.height)/(a.width/a.height)-1)>.015 or error>7:row['status']='content_review'
  else:row.update(status='auxiliary',accepted=1)
 except Exception as e:row['status']='decode_'+type(e).__name__
 return row
if __name__=='__main__':
 z=build();samples={x['image_id']:x for x in z.values()};q=D/'assist.json';cache=load(q) if q.exists() else {}
 with concurrent.futures.ThreadPoolExecutor(5) as ex:
  wait={ex.submit(quality,x):iid for iid,x in samples.items() if iid not in cache}
  for f in concurrent.futures.as_completed(wait):
   cache[wait[f]]=f.result();dump(q,cache)
 rowsout=[cache[i] for i in samples]
 write(H/'quality.csv',rowsout);print('images',len(rowsout),collections.Counter(x['status'] for x in rowsout))
 for x in z.values():
  item=cache[x['image_id']]
  if item['accepted']:
   file=D/'assist'/(item['key']+'.jpg');x.update(aux=str(file),aux_sha=sha(file))
 dump(D/'viewer.json',list(z.values()))