"""Reread all official validation sources. Human speech, points and ancestry never enter the V4 target."""
import sys,re,datetime,collections
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from tasks import *
sys.path.insert(0,str(R/'QARC-NEXT-033'))
from recover import LVIS as legacy_lvis
from sources import URL,AUX
def mapped(p):
 with p.open(encoding='utf-8-sig') as f:return dict(csv.reader(f))
def go():
 t0=time.monotonic();jobs=load(D/'jobs.json')
 oid={z['image_id'] for z in jobs if z['dataset']!='coco'};cid={int(z['image_id']) for z in jobs if z['dataset']=='coco'}
 src={x:P/(x+'.csv') for x in ['oi4human','oi4box','oi5human','oi5fullhuman','oi5box','oi5mask','oi7human','oi7point','oi5names','oi7names']}
 src.update(oi4base=O/'validation-annotations-human-imagelabels-boxable.csv',oi4names=O/'class-descriptions-boxable.csv',graph=O/'bbox_labels_600_hierarchy.json',oi6names=D/'oi6.csv',oi6vrd=D/'vrd.csv',captionsOI=D/'open_images_validation.jsonl',captionsCOCO=D/'coco_val.jsonl',coco=C/'source/annotations_trainval2017.zip',lvis=P/'lvis.zip',v6page=P/'v6.html',v7page=P/'v7.html')
 sigs={k:sha(p) for k,p in src.items()}
 for k,h in load(R/'QARC-NEXT-033/coverage.json')['source_digest'].items():
  if k in sigs:assert sigs[k]==h
 for k in ['v6page','v7page']:
  page=src[k].read_text(encoding='utf8')
  for f in ['oi5box','oi5mask']:assert URL[f] in page
 assert AUX['oi5fullhuman'] in src['v6page'].read_text(encoding='utf8')
 names=[mapped(src['oi'+str(v)+'names']) for v in range(4,8)]
 parents=collections.defaultdict(set);children=collections.defaultdict(set)
 def walk(u):
  for v in u.get('Subcategory',[]):parents[v['LabelName']].add(u['LabelName']);children[u['LabelName']].add(v['LabelName']);walk(v)
 walk(load(src['graph']))
 def closure(m,g):
  s={m};q=[m]
  while q:
   for v in g[q.pop()]-s:s.add(v);q.append(v)
  return s-{m}
 data=collections.defaultdict(lambda:collections.defaultdict(set));counts=collections.Counter()
 for k in ['oi4base','oi4human','oi4box','oi5human','oi5fullhuman','oi5box','oi5mask','oi7human','oi7point','oi6vrd']:
  for r in rows(src[k]):
   i=r.get('ImageID') or r.get('ImageId')
   if i not in oid:continue
   counts[k]+=1
   if k=='oi6vrd':
    for j in '12':data[i,r['LabelName'+j]][k].add('relation')
    continue
   mid=r.get('LabelName') or r.get('Label')
   if k=='oi7point':y='point_'+r['EstimatedYesNo']
   elif k=='oi5mask':y='+'
   elif k.endswith('box'):y='depiction' if r['IsDepiction']=='1' else '+' if float(r['Confidence'])==1 else '?'
   else:
    assert r['Source'] in ('verification','crowdsource-verification')
    y={0:'-',1:'+'}[float(r['Confidence'])]
   data[i,mid][k].add(y)
 print('OI validation records',counts,flush=True)
 cap=collections.defaultdict(list)
 for k in ['captionsOI','captionsCOCO']:
  for z in map(json.loads,src[k].open(encoding='utf8')):
   ii=z['image_id'];ii=str(ii) if k=='captionsOI' else f'{int(ii):012d}'
   if ii in oid or ii.isdigit() and int(ii) in cid:cap[ii].append(z['caption'].lower())
 ins=collections.defaultdict(set)
 with zipfile.ZipFile(src['coco']) as f:
  for it in json.loads(f.read('annotations/instances_val2017.json'))['annotations']:
   if it['image_id'] in cid and it['area']>0:ins[it['image_id']].add(it['category_id'])
  for z in json.loads(f.read('annotations/captions_val2017.json'))['annotations']:
   if z['image_id'] in cid:cap[f"{z['image_id']:012d}"].append(z['caption'].lower())
 pos,neg,cats=legacy_lvis(cid);lvis={v.replace('_',' '):k for k,v in cats.items()}
 print('LVIS linked',len(set(neg)&cid),'of',len(cid),flush=True)
 graph=load(R/'QARC-NEXT-045/graphs.json')['coco']
 def signs(i,m,allowed):
  return {y for k,vs in data[i,m].items() if k in allowed for y in vs if y in ('+','-')}
 results=[];notes=[];samples=[]
 for x in jobs:
  i=x['image_id'];m=x['mid'];label=x['name'];hist=x['group']=='history';isoi=x['dataset']!='coco'
  r=dict(key=x['opaque'],group=x['group'],axis=x['axes'],concept=m,english=label,width=x['width'],height=x['height'])
  evidence=[];a=set();b=set();other=set();conflict=False;inferred=False;drift=False;points=[];modes=[];v45=[];within=False
  if isoi:
   assert names[0][m]==label
   v45=[y.get(m,'') for y in names[1:]];drift=any(y!=label for y in v45)
   evidence=[k+'='+'/'.join(sorted(v)) for k,v in sorted(data[i,m].items())]
   a=signs(i,m,['oi4base','oi4human','oi4box']);b=signs(i,m,['oi5fullhuman','oi5human','oi5box','oi5mask','oi7human'])
   assert not signs(i,m,['oi4base'])
   for scope in [['oi4base','oi4human','oi4box'],['oi5human','oi5fullhuman','oi5box','oi5mask'],['oi7human']]:
    haschild=any('+' in signs(i,k,scope) for k in closure(m,children))
    negparent=any('-' in signs(i,k,scope) for k in closure(m,parents))
    term=signs(i,m,scope);inferred|=haschild
    within|=len(term)>1 or ('-' in term and haschild) or ('+' in term and negparent)
    modes.append(''.join(sorted(term)))
   conflict=within or len(a|b)>1
   points=[v for y in data[i,m].values() for v in y if v not in ('+','-')]
  else:
   ii=int(i);assert ii in neg and i==f'{ii:012d}'
   with Image.open(C/'media/png'/(i+'.png')) as im:area={val+1 for n,val in im.getcolors() if val!=255 and n>0}
   def present(j):return j in area or j in ins[ii]
   if m.startswith('leaf:'):
    j=int(m[5:])
    if j in area:a.add('+');evidence.append('stuff_pixel')
    if j in ins[ii]:a.add('+');evidence.append('instance')
   else:
    for u,v in graph[1]:
     if graph[0][u]==m and graph[0][v].startswith('leaf:') and present(int(graph[0][v][5:])):inferred=True
   if label in ('carrot','dining table','frisbee','oven'):
    lv=lvis[label]
    if lv in pos[ii]:b.add('+');evidence.append('LVIS+')
    if lv in neg[ii]:b.add('-');evidence.append('LVIS-')
   conflict=len(a|b)>1 or '-' in b and inferred
   assert inferred==bool(x['implied_by'])
  mention=sum(bool(re.search(r'(?<!\w)'+re.escape(label.lower())+r's?(?!\w)',s)) for s in cap[i])
  if conflict:status='CONFLICTED'
  elif a:status='DIRECT_POSITIVE' if '+' in a else 'EXPLICIT_NEGATIVE'
  elif b:status='AMBIGUOUS' if drift else 'CROSS_VERSION_DIRECT'
  elif inferred:status='ANCESTOR_DERIVED'
  elif points or mention:status='UNRESOLVED'
  else:status='UNANNOTATED'
  r.update(status=status,direct_V4_or_COCO=''.join(sorted(a)),aux_signs=''.join(sorted(b)),same_name=int(not drift),v5=v45[0] if isoi else '',v6=v45[1] if isoi else '',v7=v45[2] if isoi else '',v4_sign=modes[0] if isoi else '',v5_v6_sign=modes[1] if isoi else '',v7_sign=modes[2] if isoi else '',within_conflict=int(within),implied=int(inferred),evidence='|'.join(evidence),caption_count=len(cap[i]),mentions=mention,verified_binary=int(status in ('DIRECT_POSITIVE','EXPLICIT_NEGATIVE')),origin_unchanged=1)
  results.append(r)
  if r['verified_binary']:samples.append([r['key'],r['english'],r['evidence']])
 write(H/'evidence.csv',sorted(results,key=lambda r:r['key']))
 summary=dict(by_group={g:collections.Counter(r['status'] for r in results if r['group']==g) for g in ['history','natural']},tasks=len(results),v4_additions=len(samples),files=sigs,oi_rows=counts,images=dict(oi=len(oid),coco=len(cid)),described=sum(bool(z['caption_count']) for z in results),caption_matches=sum(bool(z['mentions']) for z in results),name_variants=sum(not z['same_name'] for z in results),duration=time.monotonic()-t0)
 print(summary['by_group'],samples[:10],summary['duration']);dump(H/'recovery.json',summary)
if __name__=='__main__':go()