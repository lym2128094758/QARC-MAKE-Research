"""Independent row-first joins. Extra evidence never overwrites frozen targets."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from tasks import *
def verify():
 tasks=load(D/'jobs.json');mapping={x['opaque']:x for x in tasks};idx={(x['image_id'],x['mid']):x['opaque'] for x in tasks}
 evidence={r['key']:r for r in rows(H/'evidence.csv')};assert len(mapping)==len(idx)==len(evidence)==373
 direct=collections.defaultdict(set)
 for src in ['oi4human','oi5fullhuman','oi7human']:
  with (P/(src+'.csv')).open() as f:
   for row in csv.reader(f):
    task=idx.get((row[0],row[2]))
    if task:direct[task,src].add('+' if float(row[3]) else '-')
 for k,r in evidence.items():
  if r['axis']=='coco':continue
  for name,col in [('oi4human','v4_sign'),('oi5fullhuman','v5_v6_sign'),('oi7human','v7_sign')]:
   assert direct[k,name]==set(r[col]),(k,name)
  assert not r['direct_V4_or_COCO']
 projected=[];co=load(D/'coef.json');info=load(R/'QARC-NEXT-052/label-need.json')
 for policy in ('V4','cross_exact_name','cross_both_no_depiction','cross_both_no_depiction_plus_ancestor'):
  aux={}
  for k,r in evidence.items():
   if policy=='V4':continue
   if r['status']=='CROSS_VERSION_DIRECT':
    if policy!='cross_exact_name' and (r['v5_v6_sign']!=r['v7_sign'] or 'depiction' in r['evidence']):continue
    aux[mapping[k]['token']]=int(r['aux_signs']=='+')
   if policy.endswith('ancestor') and r['status']=='ANCESTOR_DERIVED' and r['group']=='natural':aux[mapping[k]['token']]=1
  for method,v in co.items():
   t=info['old601/'+method];n=4*t['n'];fixed=t['known']+sum(v[q]*(2*y-1) for q,y in aux.items() if q in v);unknown=len(set(v)-aux.keys())
   lo=(fixed-unknown)/n;hi=(fixed+unknown)/n
   if policy=='V4':assert lo==t['lo'] and hi==t['hi']
   projected.append(dict(status=policy,method=method,N=t['n'],known_positive=sum(aux.values()),known_negative=len(aux)-sum(aux.values()),union_pending=343-len(aux),matched=len(v)-unknown,pending=unknown,lower=lo,upper=hi))
 write(H/'sensitivity.csv',projected)
 print('PASS 373 joins, independent V4/V5/V7 image-level signs and 12 sensitivity cells')
def orient():
 out=load(D/'viewer.json');old=list(rows(H/'quality.csv'));review=[]
 for z in old:
  z['display_rotation']=0
  if z['status']!='content_review':continue
  x=next(r for r in out if r['opaque']==z['key']);p=D/'assist'/(z['key']+'.jpg')
  a,b=[ImageOps.exif_transpose(Image.open(y)).convert('RGB') for y in (x['file'],p)]
  def small(x):return np.asarray(x.resize((64,64),Image.Resampling.LANCZOS),float)
  info=[]
  for angle in (0,90,180,270):
   m=b.rotate(angle,expand=True);error=abs(small(a)-small(m)).mean()
   info.append(dict(deg=angle,mae=float(error),aspect_error=abs((m.width/m.height)/(a.width/a.height)-1),larger=bool(m.width>a.width and m.height>a.height)))
  accepted=[f for f in info if f['mae']<=7 and f['aspect_error']<=.015 and f['larger']]
  if len(accepted)==1:
   angle=accepted[0]['deg'];z.update(display_rotation=angle,accepted=1,status='auxiliary_rotated_for_view',mae=accepted[0]['mae'])
   for y in out:
    if y['image_id']==x['image_id']:y.update(aux=str(p),aux_sha=sha(p),rotation=angle)
  review.append(dict(key=z['key'],cases=info))
 dump(H/'orientation.json',review);write(H/'quality-final.csv',old);dump(D/'ready.json',out)
 print('media',len(old),'aux',sum(int(z['accepted']) for z in old),'linked tasks',sum('aux' in z for z in out))
if __name__=='__main__':verify();orient()