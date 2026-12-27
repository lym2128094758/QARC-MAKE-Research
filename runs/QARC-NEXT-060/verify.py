"""Independent stdlib replay of the support and action-risk tables. No scorer, solver or original data mappings."""
import json,csv,gzip,collections,itertools,math,hashlib,time
from pathlib import Path
H=Path(__file__).resolve().parent
if not __debug__:raise RuntimeError('enable Python assertions')
def rows(name):
 return list(csv.DictReader((H/(name+'.csv')).open(encoding='utf8')))
def check(x,y):
 if y is None:assert x=='NA',x
 else:assert abs(float(x)-y)<1e-8,(x,y)
def support(r,k):return set(i for i in range(4) if all(m&(1<<i)==0 for m in r['withdrawals'][k]))
def metrics(g,keys,k):
 observed=[];p=neg=u=0
 for r in g:
  shared=set.intersection(*(support(r,j) for j in keys))
  for m in r['withdrawals'][k]:
   for i in shared:
    s=r['display'][str(m)][i];assert s is not None
    if r['y'][i]<0:u+=1;continue
    y=r['y'][i];observed.append((r['names'][i],y,s));p+=y;neg+=1-y
 return observed,p,neg,u
def ap(x):
 # AP as mean over positive records of precision above that record's inclusive score cutoff.
 vals=collections.defaultdict(list)
 for c,y,s in x:vals[c].append((y,s))
 per=[]
 for seq in vals.values():
  if len({y for y,s in seq})<2:continue
  prec=[]
  for y,s in seq:
   if y:
    top=[i for i,z in seq if z>=s];prec.append(sum(top)/len(top))
  per.append(sum(prec)/len(prec))
 return sum(per)/len(per) if per else None
def main():
 t=time.time();D=['exact','lowest','violation'];masks={(r['cell'],r['key']):r for r in rows('masks')}
 groups=collections.defaultdict(list);total=0;events=0;ap_groups=0
 for r in map(json.loads,gzip.open(H/'trace.jsonl.gz')):
  groups[r['cell']].append(r);total+=1;w=r['withdrawals']
  row=masks.pop((r['cell'],r['key']))
  assert len(w['random50'])==50 and len(w['uniform24'])==24 and all(len(w[k])==1 for k in D)
  for label,ks in [('det',D),('common53',D+['random50']),('enum24',D+['uniform24'])]:
   assert int(row[label])==sum(2**i for i in set.intersection(*(support(r,k) for k in ks)))
  for k in ('random50','uniform24'):
   assert list(map(int,row['survival'+k[-2:]].split('|')))==[sum(m>>i&1==0 for m in w[k]) for i in range(4)]
  assert all(m!=0 for m in w['uniform24'])
  for a in range(4):assert sum(m>>a&1 for m in w['uniform24'])>=6
  assert not int(row['common53']) and not int(row['enum24'])
  events+=bool(int(row['det']))
 assert not masks and total==3127
 qual={(r['cell'],r['scheme'],r['method']):r for r in rows('quality')}
 obs={(r['cell'],r['method']):r for r in rows('action')}
 pair={(r['cell'],r['comparison']):r for r in rows('paired')}
 for cell,g in groups.items():
  for ks in [D,*itertools.combinations(D,2)]:
   for k in ks:
    x,p,n,u=metrics(g,ks,k);r=qual[cell,'A' if len(ks)==3 else 'B_'+'_'.join(ks),k]
    for a,b in [('pos',p),('neg',n),('unknown',u)]:check(r[a],b)
    positive=[y for c,y,s in x if 2*s>=25*2**40]
    check(r['known_f1'],2*sum(positive)/(len(positive)+p) if p*n else None)
    ma=ap(x);check(r['known_map'],ma);ap_groups+=ma is not None
  for k in D+['random50','uniform24']:
   a=obs[cell,k];den=len(g)*len(g[0]['withdrawals'][k]);withdraw=empty=0
   lows=highs=dl=dh=0
   for r in g:
    hist=collections.Counter(r['withdrawals'][k]);truth=[z for z in range(16) if all(y<0 or (z>>j&1)==1-y for j,y in enumerate(r['y']))]
    withdraw+=sum(m.bit_count()*cnt for m,cnt in hist.items());empty+=hist[15]
    loss=[sum((x^m).bit_count()*v for m,v in hist.items()) for x in truth]
    ref=r['withdrawals']['exact'][0];delta=[y-(x^ref).bit_count()*sum(hist.values()) for x,y in zip(truth,loss)]
    lows+=min(loss);highs+=max(loss);dl+=min(delta);dh+=max(delta)
   for key,val in [('withdraw',withdraw/den),('coverage',1-withdraw/(4*den)),('empty',empty/den),('lo',lows/(4*den)),('hi',highs/(4*den))]:check(a[key],val)
   if k!='exact':
    check(pair[cell,k]['lo'],dl/(4*den));check(pair[cell,k]['hi'],dh/(4*den))
 print('PASS',total,'visual contracts',events,'positive deterministic support rows',len(obs),'action cells',len(pair),'paired bounds',ap_groups,'nonempty A/B macro AP comparisons')
 # Validate independent masks from the supplementary acoustic controls.
 au=rows('audio-masks')
 for r in au:
  assert not int(r['all53']) and not int(r['all24'])
  for name,n in [('enum',24),('draws',50)]:
   mm=list(map(int,r[name].split()));assert len(mm)==n
   det=[int(r[k]) for k in D]
   assert all(any((m>>i)&1 for m in det+mm) for i in range(4))
 assert len(au)==36
 print('PASS',len(au),'supplementary audio conditions. Seconds',time.time()-t)
if __name__=='__main__':main()
