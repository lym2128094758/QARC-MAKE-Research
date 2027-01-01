import csv,hashlib,json,os,sys
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parent
sys.path.insert(0,str(R/'QARC-NEXT-050'))
from acquire import dh,A,B,P
from PIL import Image
import numpy as np
def read(p):return json.loads(p.read_bytes())
ids=set()
for r in csv.DictReader((R/'QARC-NEXT-054/audit/overlap.csv').open(encoding='utf-8-sig')):
 if r['source']!='oi':continue
 p=A/r['table'];assert '007' not in p.as_posix() and hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256']
 with np.load(p,allow_pickle=False) as z:ids.update(z['ids'].tolist())
ids.update(x.stem for x in (A/'QARC-056-065/same-id').glob('*.jpg'))
for p in [B/'oi/plan.json',A/'NEXT081/093/plan.json']:ids.update(x['id'] for x in read(p))
q=list(csv.DictReader((R/'QARC-NEXT-117/visual-queue-raw512.csv').open(encoding='utf-8-sig')))
actual=[r['image_id'] for r in q]
pool=[r['ImageID'] for r in csv.DictReader((P/'papers/validation-images-with-rotation.full.csv').open(encoding='utf-8-sig')) if r['Subset']=='validation' and r['License'].split('://')[-1].strip('/')=='creativecommons.org/licenses/by/2.0' and r['ImageID'] not in ids]
expected=sorted(pool,key=lambda x:hashlib.sha256(('NEXT117:oi:'+x).encode()).digest())[:512]
print('previous',len(ids),'overlap',len(set(actual)&ids),'eligible',len(pool),'order matches',actual==expected,'same set',set(actual)==set(expected),flush=True)
known=read(B/'known.json')
for base in [B/'oi',B/'coco',A/'NEXT081/093/oi']:
 for p in base.glob('*.json'):
  r=read(p)
  if 'sha' in r:known.append((r['sha'],r['dhash']))
hs={s for s,h in known};ds={h for s,h in known};print('hashes',len(hs),len(ds),flush=True)
rows=[]
for r in q:
 p=A/'NEXT117/media'/(r['image_id']+'.jpg')
 with Image.open(p) as im:h=dh(im)
 s=hashlib.sha256(p.read_bytes()).hexdigest();dist=min((h^j).bit_count() for j in ds)
 ok=s not in hs and dist>3
 if ok:ds.add(h);hs.add(s)
 else:print('exclude',r['rank'],dist)
 rows.append([r['rank'],s,dist,int(ok)])
with (H/'dedup.csv').open('w',newline='') as f:
 w=csv.writer(f,lineterminator='\n');w.writerow(['rank','sha256','nearest_dhash','admit']);w.writerows(rows)
print('admitted',sum(r[-1] for r in rows))
assert actual==expected and not set(actual)&ids and len(set(actual))==512 and [r[0] for r in rows if not r[-1]]==['328']
