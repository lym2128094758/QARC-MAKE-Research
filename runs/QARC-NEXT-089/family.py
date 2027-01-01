"""Exact certificate on two joined centres with m leaves; independent of LP."""
from fractions import Fraction as F
from itertools import combinations
from pathlib import Path
import csv
def verify(m,e):
 n=m+2;A=[(0,1)]+[(i,j) for i in range(2) for j in range(2,n)]
 # y is the set of true concepts, action is the pair kept
 def loss(a,y):return 2*(max(sum(j in y for j in b) for b in A)-sum(j in y for j in a))
 t=min(e,F(1,m));u=1/(1+F(1,m)-t);h=1-u;b=m*t*(1-t)/(1+(m-2)*t)
 q={a:(h if a==(0,1) else u*(1-b if a[0]==0 else b)/m) for a in A}
 assert sum(q.values())==1 and min(q.values())>=0
 def p(a,ans):
  if e>=F(1,m):return int(a==(0,1))
  return h if a==(0,1) else (u/m if a[0]==1-ans else 0)
 def pr(y,ans,i=0):return 1-e if (i in y)==ans else e
 def payoff(y,ans,a):return pr(y,ans)*loss(a,y)
 # adversary may be any subset, reduced by leaf permutation
 Y=[tuple([i for i in [0,1] if mask>>i&1]+list(range(2,2+j))) for mask in range(4) for j in range(m+1)]
 L={(a,y):loss(a,y) for a in A for y in set(Y+A)}
 for s in [0,1]:assert sum(p(a,s) for a in A)==1
 upper=max(sum(pr(y,s)*p(a,s)*L[a,y] for s in (0,1) for a in A) for y in Y)
 def lower(i):return sum(min(sum(q[y]*pr(y,s,i)*L[a,y] for y in A) for a in A) for s in (0,1))
 assert lower(0)==upper==2*u,(m,e,lower(0),upper,2*u,b)
 if e>=F(1,m):assert min(lower(i) for i in range(n))==2
 return upper/n
if __name__=='__main__':
 N=0
 for m in range(3,11):
  for e in [F(0),F(1,10),F(1,m)-F(1,1000),F(1,m),F(1,m)+F(1,1000),F(1,2)]:
   verify(m,e);N+=1
 for row in list(csv.reader((Path(__file__).resolve().parents[1]/'pilot/results.csv').open(encoding='utf-8-sig')))[1:]:
  v=verify(4,F(row[0]))
  assert all(abs(F(r)-(v if j in [0,4] else F(1,3)))<=F(1,10**10) for j,r in enumerate(row[1:]))
 print('PASS',N,'rational cases; all 48 historical cells')


