"""How many labels would actually identify the frozen estimand? No use of later versions to set targets."""
from pathlib import Path
import csv,json,gzip,collections,math
H=Path(__file__).resolve().parent;R=H.parent
def read(n):return list(map(json.loads,gzip.open(R/('QARC-NEXT-'+n)/'decisions.gz')))
rows=read('050');targets=[];data={}
for axis in ['old601','coco']:
 group=[z for z in rows if z['group']=='A' and z['axis']==axis and z['b']==1];n=len(group)
 for rule in ['score','gap','regret']:
  coeff=collections.Counter();known=0;switches=0
  for r in group:
   m=r['act'][rule];e=r['act']['exact'];switches+=int(m!=e)
   for j,t in enumerate(r['y']):
    sign=((m>>j)&1)-((e>>j)&1)
    if not sign:continue
    if t<0:coeff[(r['key'],r['q'][j])]+=sign
    else:known+=sign*(2*t-1)
  assert all(abs(x)==1 for x in coeff.values())
  d=len(coeff);scale=4*n
  for (key,j),w in sorted(coeff.items()):targets.append([axis,rule,key,j,w])
  tol={str(x):max(0,d-math.floor(x*scale/2)) for x in [0,.01,.025,.05,.1]}
  # iid fair answers only as a planning assumption. Exact stopping by remaining max margin.
  states={known:1.};exp=0;maxcost=0
  for remaining in range(d,0,-1):
   new=collections.Counter()
   for x,p in states.items():
    if abs(x)>remaining:continue
    exp+=p;maxcost=d-remaining+1;new[x+1]+=p*.5;new[x-1]+=p*.5
   states=new
  data[axis,rule]=dict(n=n,switch=switches,unknown=d,images=len(set(x for x,j in coeff)),known=known,lo=(known-d)/scale,hi=(known+d)/scale,tolerance=tol,fair_sign_mean=exp,worst_sign=maxcost)
with (H/'new-labels.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['axis','rule','key','node','withdraw_diff']);w.writerows(targets)
out={'/'.join(k):v for k,v in data.items()}
(H/'label-need.json').write_text(json.dumps(out,indent=1));print(out)
