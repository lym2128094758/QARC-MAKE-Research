"""Portable secondary audit. Uses released flow bits and stored adjudication-free annotations only."""
import csv,math,json,gzip,collections,itertools
from pathlib import Path
if not __debug__:raise RuntimeError()
W=Path(__file__).resolve().parent.parent/'QARC-NEXT-051'
def table(n):
 with (W/n).open(encoding='utf-8-sig') as g:return list(csv.DictReader(g))
def stream(n):return map(json.loads,gzip.open(W/n))
def close(x,y):assert abs(float(x)-y)<1e-9,(x,y)
rows=0;arms=0;joined={}
for m in ['siglip','oidv2']:
 counts=collections.defaultdict(dict);observed=set()
 for ds,key,cal,fam,d,k in stream(m+'-flow.gz'):
  assert key not in counts[ds,cal,fam] and (not k or d)
  counts[ds,cal,fam][key]=(int(d),int(k))
  if k:observed.add((ds,cal,fam,key))
  rows+=1
 for r in table(m+'-cells.csv'):
  l=counts[r['ds'],r['cal'],r['family']]
  assert (len(l),*map(sum,zip(*l.values())))==tuple(int(r[k]) for k in ['N','D','K']);arms+=1
 for r in table(m+'-transitions.csv'):
  a,b=[counts[r['ds'],cal,r['family']] for cal in ('native','z')]
  assert a.keys()==b.keys()
  d=collections.Counter((a[k][0],b[k][0]) for k in a)
  diff=collections.Counter((a[k][1],b[k][1]) for k in a if a[k][0] and b[k][0])
  assert [d[1,1],d[1,0],d[0,1],d[0,0],diff[1,0],diff[0,1],diff[1,1]]==[int(r[j]) for j in ('bothD','onlyNativeD','onlyZD','neither','nativeOnlyK_on_both','zOnlyK_on_both','sharedK')]
 for z in stream(m+'-events.gz'):
  k=(z['ds'],z['cal'],z['family'],z['key']);observed.remove(k)
  assert z['act']['score'] in z['opt'] and z['act']['exact'] in z['opt']
  if k[0]=='oi' and z['act']['score']!=z['act']['exact']:joined[m,*k[1:]]=z
 assert not observed
print('PASS flow rows, arms, OI discordances',rows,arms,len(joined))
by=collections.defaultdict(list);seen=set()
for z in json.loads((W/'versions-extra.json').read_bytes())['records']:
 k=tuple(z[j] for j in ('model','cal','family','key'));v=z['version'];raw=joined[k]
 assert (v,k) not in seen and (v!='V4' or raw['y']==z['y'])
 seen.add((v,k))
 def loss(m,y):return sum(t==((m>>j)&1) for j,t in enumerate(y))/4
 diff=[loss(raw['act']['score'],y)-loss(raw['act']['exact'],y) for y in itertools.product([0,1],repeat=4) if all(t<0 or t==p for p,t in zip(y,z['y']))]
 assert (min(diff),max(diff))==(z['lo'],z['hi'])
 by[k[:3]+(v,)].append((min(diff),max(diff)))
assert seen==set(itertools.product(['V4','V5','V7'],joined))
for z in table('versions-extra.csv'):
 items=by.pop(tuple(z[j] for j in ['model','cal','family','version']))
 assert [sum(h<0 for l,h in items),sum(l>0 for l,h in items),sum(l==h==0 for l,h in items)]==[int(z[j]) for j in ['win','loss','tie_changed']]
 for j,a in enumerate(['lo','hi']):close(z[a],sum(r[j] for r in items)/int(z['n']))
assert not by
print('PASS version records',len(seen))
