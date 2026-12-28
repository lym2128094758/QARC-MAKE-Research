"""One query under worst answers, no human or test truths."""
from fractions import Fraction as F
import csv,json,sys
from pathlib import Path
H=Path(__file__).resolve().parent
P=H.parent/'QARC-NEXT-075'
if not __debug__:raise RuntimeError
def solve(a,k,i,t):
 import numpy as np
 from scipy.optimize import linprog
 truth=[j for j in range(1<<k) if (j>>i)&1==t]
 m=len(a);L=np.array([[k-(x^j).bit_count() for x in a] for j in truth])
 M=L-L.min(1,keepdims=True)
 v=linprog([0]*m+[1],np.c_[M,-np.ones(len(M))],np.zeros(len(M)),[[1]*m+[0]],[1],bounds=[(0,None)]*m+[(None,None)])
 assert v.success
 rat=lambda z:str(F(float(z)).limit_denominator(10**6))
 return {'p':list(map(rat,v.x[:-1])),'q':{str(y):rat(w) for y,w in zip(truth,-v.ineqlin.marginals) if w>1e-10}}
def verify(a,k,i,t,w):
 p=list(map(F,w['p']));q={int(y):F(b) for y,b in w['q'].items()}
 assert len(p)==len(a) and sum(p)==sum(q.values())==1 and min(p)>=0 and min(q.values())>0
 assert all(0<=y<1<<k and y>>i&1==t for y in q)
 loss=lambda x,y:sum((x>>j&1)==(y>>j&1) for j in range(k))
 # Worst truth outside known position is complement of the hindsight comparator
 upper=max(sum(b*(loss(x,y)-loss(z,y)) for b,x in zip(p,a)) for z in a for y in [((1<<k)-1-z)&~(1<<i)|t<<i])
 lower=min(sum(b*(loss(x,y)-min(loss(z,y) for z in a)) for y,b in q.items()) for x in a)
 assert lower==upper
 return lower/k
def main():
 games=json.loads((P/'games.json').read_bytes());path=H/'onebit.json';fresh='--check' not in sys.argv
 cert={} if fresh else json.loads(path.read_bytes());table={};N=0
 for key,g in games.items():
  a=g['A'];k=g['k'];v=F(g['opt'])
  if len(a)<2:continue
  if fresh:cert[key]=[[solve(a,k,i,t) for t in [0,1]] for i in range(k)]
  gain=[v-max(verify(a,k,i,t,cert[key][i][t]) for t in [0,1]) for i in range(k)]
  assert min(gain)>=0
  table[key]=dict(game=key,base=str(v),gain=str(max(gain)),zero=gain.count(0),best=' '.join(str(i) for i,c in enumerate(gain) if c==max(gain)),by_position=' '.join(map(str,gain)))
  N+=2*k
 if fresh:
  path.write_text(json.dumps(cert))
  with (H/'onebit.csv').open('w',newline='') as f:
   w=csv.DictWriter(f,list(next(iter(table.values()))));w.writeheader();w.writerows(table.values())
 else:assert [{k:str(v) for k,v in x.items()} for x in table.values()]==list(csv.DictReader((H/'onebit.csv').open()))
 print(len(table),'games',N,'conditional certificates')
 for k in [5,6]:
  z=[x for x in csv.DictReader((P/'rows.csv').open()) if int(x['k'])==k and int(x['m'])>1]
  u=[x for x in z if F(table[x['game']]['gain'])>0]
  print(k,len(z),len(u),len({x['ref'] for x in u}),max(F(table[x['game']]['gain']) for x in z))
  for x in z:
   if x['ref']=='050-96':print(k,x['b'],table[x['game']])
if __name__=='__main__':main()
