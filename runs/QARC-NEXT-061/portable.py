"""Offline standard-library verifier for device counts and calibrated binomial intervals."""
from pathlib import Path
import csv,json,math,gzip,collections,hashlib
H=Path(__file__).resolve().parent
sg=H.parent/'QARC-NEXT-053/audio/singapore.json.gz'
def check():
 if not __debug__:raise RuntimeError('assertions required')
 assert hashlib.sha256(sg.read_bytes()).hexdigest()=='34a164817890d13d14a2fa817ef5c67275ceafacd93aa9677633be4892359724'
 with (H/'sensors.csv').open(encoding='utf8') as f:inputs={(round(100*float(x['tau'])),int(x['fold'])):x for x in csv.DictReader(f)}
 with (H/'times.csv').open(encoding='utf8') as f:positive={(round(100*float(x['tau'])),int(x['fold']),int(x['idx'])) for x in csv.DictReader(f)}
 assert len(inputs)==39
 dct={}
 for g in json.load(gzip.open(sg)):
  axis=g['axis'];e=[(axis.index(x.split('-')[0]),i) for i,x in enumerate(axis) if '-' in x]
  for t in (15,20,30):
   u=inputs[t,g['fold']]
   n=len(g['scores']);d=k=0
   S=25<<40;T=t*S//100;E=S//10
   for i,row in enumerate(g['scores']):
    ranking=set(sorted(range(len(row)),key=lambda j:(-row[j],axis[j]))[:4])
    def violation(p,q,fixed,free):
     a=S if p==free else row[p] if p in fixed else row[p]+T
     b=0 if q==free else row[q] if q in fixed else row[q]-T
     return b>a+E
    if any(violation(p,q,(),None) for p,q in e):continue
    d+=1
    if all(any(violation(p,q,ranking,f) for p,q in e) for f in ranking):
     k+=1;positive.remove((t,g['fold'],i))
   assert (n,d,k)==tuple(int(u[j]) for j in ['N','D','K'])
   # Independent inversion of the exact noncoverage probabilities.
   def cdf(p,j):
    return math.fsum(math.exp(math.lgamma(d+1)-math.lgamma(d-m+1)-math.lgamma(m+1)+m*math.log(p)+(d-m)*math.log1p(-p)) for m in range(j+1))
   assert abs(cdf(float(u['cp_high']),k)-.025)<1e-8
   if k:assert abs(cdf(float(u['cp_low']),k-1)-.975)<1e-8
   else:assert float(u['cp_low'])==0
   dct[t,g['fold']]=n,d,k
 assert not positive
 for rec in json.loads((H/'concentration.json').read_bytes()):
  t=round(100*rec['tau']);n,d,k=map(sum,zip(*(v for (a,b),v in dct.items() if a==t)))
  assert [n,d,k]==[rec['N'],rec['D'],rec['K']]
  rates=[]
  for j in range(13):
   r=inputs[t,j];x,u,v=dct[t,j]
   assert [d-u,k-v]==[int(r[c]) for c in ['remove_D','remove_K']]
   rates.append((k-v)/(d-u));assert abs(float(r['remove_rate'])-rates[-1])<1e-12
  assert rec['exclusion_range']==[min(rates),max(rates)]
  print('PASS sensors',t,n,d,k,min(rates),max(rates))
if __name__=='__main__':check()
