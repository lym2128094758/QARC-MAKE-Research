"""Independent intervals and check every identified strategy difference, no model re-evaluation."""
import csv,json,gzip,math,hashlib,sys
from pathlib import Path
H=Path(__file__).resolve().parent
obs=list(map(json.loads,gzip.open(H/'positions.jsonl.gz')))
assert len(obs)==162
hist={r['u'] for r in map(json.loads,gzip.open(H.parent/'QARC-NEXT-034/positions.jsonl.gz'))}
with gzip.open(H.parent/'QARC-NEXT-038/paired.csv.gz','rt') as f:allow={r['key'] for r in csv.DictReader(f) if r['source']=='id-matched' and int(r['K']) and not int(r['overlap'])}
assert len(allow)==81
for b in [0,1]:assert {r['key'] for r in obs if r['b']==b}==allow
checks=0
for row in csv.DictReader((H/'results.csv').open()):
 c=float(row['c']);m=row['control'];b=int(row['delta']);sums=[0.,0.];count=0
 for r in obs:
  if r['b']!=b:continue
  a=r['methods']['exact'][0];f=r['methods'][m]
  for j,t in enumerate(r['labels']):
   count+=1
   def loss(y,x):return (1-x) if y else c*x
   e=[loss(y,a[j])-sum(loss(y,v[j]) for v in f)/len(f) for y in ([0,1] if t<0 else [t])]
   sums[0]+=min(e);sums[1]+=max(e)
  assert not any(all(v[i] for k in ['exact','lowest','violation','random50'] for v in r['methods'][k]) for i in range(4))
 assert count==324 and abs(sums[0]/count-float(row['lo']))<1e-12 and abs(sums[1]/count-float(row['hi']))<1e-12
 checks+=1
a=[r for r in obs if r['methods']['exact']!=r['methods']['violation']]
assert len(a)==1 and a[0]['b']==1
r=a[0]
assert r['q']==[332,28,15,68] and r['labels']==[1,0,-1,1] and r['methods']['exact']==[[1,1,1,0]] and r['methods']['violation']==[[1,0,1,1]]
print('PASS disjoint events',len(allow),'contracts',len(obs),'paired rows',checks,'different masks',len(a),'conditional point loss',2/324,'without discordant image',0)
if len(sys.argv)>1:
 import numpy as np
 A=Path(sys.argv[1]);P=A.parent/'public-rebuild-v1/papers'
 f=np.load(A/'clip-v2/scores.npz');ii=next(i for i,v in enumerate(f['ids']) if hashlib.sha256(('QARC-LONG-001:OI:'+v).encode()).hexdigest()[:20]==r['key'])
 iid=f['ids'][ii];names=dict(csv.reader((P/'class-descriptions-boxable.csv').open()))
 audit={'key':r['key'],'sources':{},'bytes_match_A0':json.loads((A/'id-matched-v2'/(iid+'.json')).read_bytes())['exact']}
 for path in [P/'validation-annotations-human-imagelabels-boxable.csv',A/'private/oi5human.csv',A/'private/oi7human.csv']:
  found={x['LabelName']:{'0.0':0,'1.0':1,'1':1,'0':0}[x['Confidence']] for x in csv.DictReader(path.open()) if x['ImageID']==iid and x['LabelName'] in f['mids'][r['q']]}
  audit['sources'][path.name]={names[k]:v for k,v in found.items()}
 assert audit['sources']['validation-annotations-human-imagelabels-boxable.csv']['Doll']==0 and audit['sources']['validation-annotations-human-imagelabels-boxable.csv']['Person']==1
 # Exact feasible envelopes for every single deletion with up to one free label.
 from graphlib import TopologicalSorter
 ax=f['mids'].tolist();links=[]
 def visit(root):
  for z in root.get('Subcategory',[]):
   if root['LabelName'] in ax and z['LabelName'] in ax:links.append((ax.index(root['LabelName']),ax.index(z['LabelName'])))
   visit(z)
 visit(json.loads((P/'bbox_labels_600_hierarchy.json').read_bytes()))
 order=list(TopologicalSorter({j:[a for a,c in links if c==j] for j in range(len(ax))}).static_order());links.sort(key=lambda t:order.index(t[1]))
 p=json.loads((H.parent/'QARC-NEXT-038/contrast.json').read_bytes());S=25*2**40;t=S//5;e=S//10
 score=np.rint((1/(1+np.exp(-(f['cos'][ii].astype(float)-p['mu'])/p['sigma'])))*2**40).astype('int64')*25
 candidates=[]
 for removed in [None]+r['q']:
  keep=[v for v in r['q'] if v!=removed]
  for free in [None]+keep:
   lo=np.maximum(0,score-t);hi=np.minimum(S,score+t)
   lo[keep]=hi[keep]=score[keep]
   if free is not None:lo[free]=0;hi[free]=S
   for a,b in links:hi[b]=min(hi[b],hi[a]+e)
   for a,b in reversed(links):lo[a]=max(lo[a],lo[b]-e)
   if (lo>hi).any():continue
   assert removed is not None
   delta=0 if free is None else int(abs(np.clip(score[free],lo[free],hi[free])-score[free]))
   candidates.append([int(delta>0),delta,ax[removed],'' if free is None else ax[free]])
 audit['feasible_single_withdrawal_choices']=sorted(candidates)
 assert min(candidates)[2]==ax[68] and ax[28] in [z[2] for z in candidates]
 (H/'counterexample.json').write_text(json.dumps(audit,indent=2),encoding='utf8');print(audit)
