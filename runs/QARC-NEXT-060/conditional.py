"""Complete-case diagnostics and matched-count tradeoffs; no refitting or policy changes."""
import sys,json,itertools,gzip,collections,math,csv
from pathlib import Path
H=Path(__file__).resolve().parent;sys.path.insert(0,str(H))
from metrics import quality,samples,ratio,D,M,common,put,paired
import numpy as np
groups=collections.defaultdict(list)
for r in map(json.loads,gzip.open(H/'trace.jsonl.gz')):groups[r['cell']].append(r)
rows=[];out=[];links=[];buckets=[]
for cell,g in sorted(groups.items()):
 for target in ('all_four_known','A_complete'):
  selected=[]
  for r in g:
   mask=15 if target=='all_four_known' else common(r,D)
   if mask and all(t>=0 for i,t in enumerate(r['y']) if mask>>i&1):selected.append((r,mask))
  for k in M if target=='all_four_known' else D:
   values=[];loss=0
   for r,mask in selected:
    values.extend(samples(r,k,mask))
    if mask==15:
     x=sum(1<<i for i,v in enumerate(r['y']) if not v)
     loss+=sum((x^w).bit_count() for w in r['withdrawals'][k])/len(r['withdrawals'][k])/4
   rows.append(dict(cell=cell,subset=target,method=k,N=len(g),selected=len(selected),full_action_loss=loss/len(selected) if selected and target=='all_four_known' else 'NA',**quality(values)))
 for k in ('lowest','violation','uniform24'):
  for count in range(1,5):
   both={'exact':[],k:[]};matched=0
   for r in g:
    x=r['withdrawals']['exact'][0]
    if x.bit_count()!=count:continue
    allowed=[m for m in r['withdrawals'][k] if m.bit_count()==count]
    if not allowed:continue
    matched+=1;both['exact'].extend(samples(r,'exact',15))
    both[k].extend(samples(dict(r,withdrawals={k:allowed}),k,15))
   for method,values in both.items():
    out.append(dict(cell=cell,challenger=k,method=method,n=len(g),matched=matched,withdraw=count,coverage=1-count/4,**quality(values)))
 for order in range(24):
  counts=[0,0];loss_sum=0;mins=maxs=0
  for r in g:
   m=r['withdrawals']['uniform24'][order];mask=common(r,D)&~m
   counts[0]+=mask.bit_count();counts[1]+=sum(v>=0 and (mask>>i&1) for i,v in enumerate(r['y']))
   loss=sum((m>>i&1)==v for i,v in enumerate(r['y']) if v>=0)
   mins+=loss;maxs+=loss+r['y'].count(-1)
  links.append(dict(cell=cell,n=len(g),order=order,common_with_D=counts[0],known_common=counts[1],action_lo=mins/(4*len(g)),action_hi=maxs/(4*len(g))))
 for label in ('original','A'):
  for r in g:
   mask=common(r,D+('random50',) if label=='original' else D)
   a=[v for i,v in enumerate(r['y']) if mask>>i&1]
   kind='empty' if not a else 'all_unknown' if all(v<0 for v in a) else 'partial' if -1 in a else 'complete'
   buckets.append((cell,label,kind,'both' if 0 in a and 1 in a else 'positive_only' if 1 in a else 'negative_only' if 0 in a else 'none'))
put('complete.csv',rows);put('fixed-count.csv',out);put('orders.csv',links)
put('classification.csv',[dict(cell=c,scope=s,completeness=t,signs=u,n=v) for (c,s,t,u),v in sorted(collections.Counter(buckets).items())])
for mode in ('A_complete','all_four_known'):
 a=[r for r in rows if r['method']=='exact' and r['subset']==mode]
 print(mode,sum(r['selected'] for r in a),'strata with F1',sum(r['known_f1']!='NA' for r in a),'mAP',sum(r['known_map']!='NA' for r in a))
print(collections.Counter((t,u) for c,s,t,u in buckets if s=='A'))
