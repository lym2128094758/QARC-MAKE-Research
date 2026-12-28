"""Independent burnside count by subfamilies of position-permutation edge orbits.
Forbidden constant columns = always absent/present. For a transitive cycle of
positions one fixed bit imposes all bits on the cycle (alternating under complement).
"""
from itertools import combinations,permutations,product
from math import factorial
import json,collections
from pathlib import Path
H=Path(__file__).resolve().parent
def fixed(p,r,flip):
 n=len(p);full=(1<<n)-1
 left=set(range(n));cycles=[]
 while left:
  i=min(left);a=b=0
  while i in left:
   left.remove(i);a|=1<<i
   if a.bit_count()%2:b|=1<<i
   i=p[i]
  if not flip or a.bit_count()%2==0:cycles.append((a,b if flip else a))
 pool={sum(1<<j for j in s) for s in combinations(range(n),r)}
 orbs=[]
 while pool:
  u=min(pool);lo=full;hi=0
  while u in pool:
   lo&=u;hi|=u;pool.remove(u)
   u=sum(1<<p[i] for i in range(n) if u>>i&1)^(full if flip else 0)
  orbs.append((lo,hi))
 def rec(i,lo,hi):
  if i==len(cycles):return (1<<sum((a&lo)==lo and not (b&hi) for a,b in orbs))-1
  v,w=cycles[i]
  return rec(i+1,lo,hi)-rec(i+1,lo|w,hi|(v^w))-rec(i+1,lo|(v^w),hi|w)
 return rec(0,0,0)
def kind(p):
 todo=set(p);length=[]
 while todo:
  i=min(todo);c=0
  while i in todo:todo.remove(i);c+=1;i=p[i]
  length.append(c)
 return tuple(sorted(length))
def count(n,r):
 seen={};times=collections.Counter()
 for p in permutations(range(n)):
  k=kind(p);times[k]+=1;seen[k]=p
 a=sum(times[k]*fixed(p,r,0) for k,p in seen.items())
 if 2*r==n:a+=sum(times[k]*fixed(p,r,1) for k,p in seen.items())
 return a//(factorial(n)*(1+(2*r==n)))
if __name__=='__main__':
 for n in range(2,9):
  for r in range(1,min(3,n//2)+1):
   v=count(n,r);print(n,r,v)
   if n>=6 and (r<3 or n==6):assert v==json.loads((H.parent/f'QARC-NEXT-070/n{n}r{r}.json').read_bytes())['types'][0]
 print('PASS')

