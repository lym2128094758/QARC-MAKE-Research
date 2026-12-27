"""Exact inclusion-exclusion over the 24 possible orders. Uniform independent order draws with replacement."""
from pathlib import Path
from collections import defaultdict,Counter
import gzip,itertools,json,csv,sys
H=Path(__file__).resolve().parent;sys.path.insert(0,str(H))
from metrics import common,put,D
from fractions import Fraction
def calc():
 hist=defaultdict(Counter);cases=Counter();output=[]
 for r in map(json.loads,gzip.open(H/'trace.jsonl.gz')):
  a=common(r,D);orders=r['withdrawals']['uniform24'];h=hist[r['cell']];cases[r['cell']]+=1
  sub=a
  while sub:
   n=sum(m&sub==0 for m in orders)
   h[n,sub.bit_count()]+=1
   sub=(sub-1)&a
 for cell,h in sorted(hist.items()):
  for k in [1,2,5,10,20,50]:
   pp=sum(Fraction(n,24)**k*v*(-1)**(size+1) for (n,size),v in h.items())
   positions=sum(Fraction(n,24)**k*v for (n,size),v in h.items() if size==1)
   assert 0<=pp<=cases[cell] and pp<=positions
   output.append(dict(cell=cell,N=cases[cell],draws=k,expected_nonempty_contracts=float(pp),expected_positions=float(positions),max_per_position_one_draw=max([n/24 for n,z in h if z==1]+[0])))
 put('probability.csv',output)
 for k in [1,2,5,10,20,50]:
  sub=[r for r in output if r['draws']==k]
  print(k,sum(r['expected_nonempty_contracts'] for r in sub),sum(r['expected_positions'] for r in sub),max(r['max_per_position_one_draw'] for r in sub))
if __name__=='__main__':calc()
