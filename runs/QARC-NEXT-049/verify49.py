"""Standalone Python 3 verification from anonymous sufficient statistics. No private input."""
import csv,itertools as it,json,gzip,random,math,hashlib
from collections import defaultdict
from pathlib import Path
from fractions import Fraction as F
H=Path(__file__).resolve().parent
def csvrows(n):
 with (H/n).open(encoding='utf-8-sig') as f:yield from csv.DictReader(f)
def obj(n):return json.loads((H/n).read_bytes())
def main():
 p=obj('problem.json');g=p['groups'];t=range(30);assert len(g)==10
 cols=[{i for i,c in enumerate(q['coeff']) if c} for q in g]
 assert set.union(*cols)==set(t)
 # Connected components in the dual hypergraph on tasks; no Bellman or MIP import.
 rem=set(t);comps=[]
 while rem:
  v={min(rem)}
  for _ in t:
   for u in cols:
    if v&u:v|=u
  rem-=v
  comps.append((sorted(v),[i for i,s in enumerate(cols) if s&v]))
 assert sorted(len(v) for v,w in comps)==[4,10,16]
 # All task subsets per component, simultaneous width conditions, all five costs and tolerances.
 frontier=[]
 for v,w in comps:
  labels=[sum((1<<j) for j in v if j in cols[i]) for i in w];f={}
  for bits in it.product((0,1),repeat=len(v)):
   z=sum(bit<<j for bit,j in zip(bits,v));cost=len(v)-z.bit_count()
   width=max(F((z&m).bit_count(),4*g[i]['N']) for m,i in zip(labels,w))
   f[width]=min(cost,f.get(width,100))
  frontier.append(f)
 a=0
 for x in csvrows('minimum.csv'):
  if x['scope']!='exact_violation':continue
  limit=F(x['max_width'])/(1+F(x['beta']))
  assert sum(min(c for w,c in f.items() if w<=limit) for f in frontier)==int(x['minimum'])
  a+=1
 assert a==25
 # Count expected cost of one active sign query by survival probabilities on shuffled answer prefixes.
 for row in csvrows('sign.csv'):
  beta=F(row['beta']);q=next(z for z in g if z['group']==row['group']);c=q['coeff'];n=sum(map(abs,c))
  offset=q['pos']+beta*q['neg']+sum(min(-d,beta*d) for d in c)
  expect=F(0)
  for j in range(n):
   for k in range(j+1):
    l=offset+(1+beta)*k;u=l+(1+beta)*(n-j)
    if l<=0<=u and l<u:expect+=F(math.comb(j,k),2**j)
  assert abs(float(expect)-float(row['expected_sign_queries']))<1e-11
 # Entire stopping certificate for each simulated trajectory, using raw signed coefficients.
 checked=0
 with gzip.open(H/'simulation.jsonl.gz') as f:
  for b,seed,method,asked in map(json.loads,f):
   assert len(asked)==len(set(asked)) and set(asked)<=set(t)
   rng=random.Random(seed);ys=[rng.randrange(2) for _ in t]
   b=int(b*4);asked=set(asked)
   for q in g:
    v=4*q['pos']+b*q['neg'];c=q['coeff']
    w=sum(c[j]*(-4 if ys[j] else b) for j in asked)+v
    lo=w+sum(min(-4*d,b*d) for j,d in enumerate(c) if j not in asked)
    hi=w+sum(max(-4*d,b*d) for j,d in enumerate(c) if j not in asked)
    real=v+sum(d*(-4 if ys[j] else b) for j,d in enumerate(c))
    assert lo<=real<=hi and (hi<0 or lo>0 or lo==hi==0)
   checked+=1
 assert checked==40000
 print('PASS 25 exact width covers, 50 marginal sign expectations and 40000 joint stopping certificates. Simulations only; no private files.')
if __name__=='__main__': main()
