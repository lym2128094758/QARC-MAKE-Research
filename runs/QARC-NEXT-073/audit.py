"""Standalone exact checker. No optimizer, floating point or graph libraries."""
from fractions import Fraction as F
from pathlib import Path
import json,sys
def check(x):
 a=x['a'];n=x['n'];m=len(a);r=a[0].bit_count()
 if not (len(set(a))==m and all(0<=i<1<<n and i.bit_count()==r for i in a)):raise ValueError('family')
 p,q=([F(t) for t in x[k]] for k in ('p','q'))
 for w in p,q:
  if len(w)!=m or min(w)<0 or sum(w)!=1:raise ValueError('probabilities')
 def pay(w):
  z=[sum(t for t,b in zip(w,a) if b>>j&1) for j in range(n)]
  return [2*(r-sum(z[j] for j in range(n) if b>>j&1)) for b in a]
 l,h=pay(q),pay(p);lo=min(l);hi=max(h);u=max(pay([F(1,m)]*m))
 if not lo<=hi<=u or (lo,hi,u)!=tuple(F(x[k]) for k in ['lo','hi','u']):raise ValueError('bounds')
 if lo==hi and any((v and b!=lo) or (w and c!=hi) for v,w,b,c in zip(p,q,l,h)):raise ValueError('slack')
 status='optimal-uniform' if lo==u else 'strict' if hi<u else 'open'
 if 'status' in x and x['status']!=status:raise ValueError('status')
 if 'constant' in x and x['constant']!=(len(set(pay([F(1,m)]*m)))==1):raise ValueError('degree')
 if 'normalized' in x and F(x['normalized'])!=hi/n:raise ValueError('normalization')
 if 'optional' in x and x['optional']!=sum(len({b>>i&1 for b in a})==2 for i in range(n)):raise ValueError('optional')
 if x.get('alternative'):
  w=list(map(F,x['alternative']))
  if len(w)!=m or sum(w)!=1 or min(w)<0 or w==p or max(pay(w))!=lo:raise ValueError('alternative')
 return status
if __name__=='__main__':
 from collections import Counter
 for f in sys.argv[1:]:
  print(Path(f).name,Counter(check(json.loads(s)) for s in open(f,encoding='utf8')))

