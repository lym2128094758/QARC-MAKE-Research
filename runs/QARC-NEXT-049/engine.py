"""Anonymous primary problem. No access to image files, mappings, or live annotation database."""
from __future__ import annotations
from pathlib import Path
from functools import lru_cache
from fractions import Fraction
from collections import defaultdict,Counter
import itertools as it,math,json
H=Path(__file__).resolve().parent
def read(name):return json.loads((H/name).read_bytes())
P=read('problem.json');G=P['groups'];PLAN=read('plan.json')
A=tuple(tuple(r['coeff']) for r in G)
N=tuple(4*r['N'] for r in G)
T=tuple(range(len(P['confidence_rank'])))
V=tuple(zip(*A))
def bounds(beta=1,fixed=None):
 """Integer units. Divide group g by 4*N[g] for average action difference."""
 b=round(4*beta);assert b==4*beta and beta in PLAN['cost_beta']
 fixed={} if fixed is None else fixed
 assert set(fixed)<=set(T) and set(fixed.values())<={0,1}
 answer=[]
 for g,v in enumerate(A):
  t=4*G[g]['pos']+b*G[g]['neg']+sum(v[j]*(-4 if y else b) for j,y in fixed.items())
  lo=t+sum(min(-4*c,b*c) for j,c in enumerate(v) if j not in fixed)
  hi=t+sum(max(-4*c,b*c) for j,c in enumerate(v) if j not in fixed)
  answer.append((lo,hi))
 return answer
def sign(lo,hi):
 return -1 if hi<0 else (1 if lo>0 else (0 if lo==hi==0 else None))
def components():
 remain={g for g,v in enumerate(A) if any(v)}
 while remain:
  s={min(remain)}
  while True:
   z={j for j in T if any(A[g][j] for g in s)}
   new={g for g in remain if any(A[g][j] for j in z)}
   if new==s:break
   s=new
  remain-=s
  yield tuple(sorted(s)),tuple(sorted(z))
COMP=tuple(components())
class Planner:
 """Interchangeable unknowns of identical signed incidence have the same successor states."""
 def __init__(self,beta,groups,tasks):
  self.groups=groups;self.tasks=tasks;self.b=round(4*beta);self.beta=beta
  self.inc={j:tuple(V[j][g] for g in groups) for j in tasks}
  self.kinds=sorted(set(self.inc.values()))
  self.kid={j:self.kinds.index(z) for j,z in self.inc.items()}
  self.start=self.state({})
  @lru_cache(None)
  def solve(state):
   count,bd=state
   if all(sign(l,h)!=None for l,h in bd):return Fraction(0),0,(),()
   actions=[]
   for k,n in enumerate(count):
    if n and self.relevant(k,bd):
     x,y=[solve(self.next(state,k,a)) for a in (0,1)]
     actions.append((1+(x[0]+y[0])/2,1+max(x[1],y[1]),k))
   e=min(r[0] for r in actions);w=min(r[1] for r in actions)
   return e,w,tuple(k for p,q,k in actions if p==e),tuple(k for p,q,k in actions if q==w)
  self.solve=solve
 def state(self,fixed):
  c=Counter(k for j,k in self.kid.items() if j not in fixed)
  bd=bounds(self.beta,fixed)
  return tuple(c[k] for k in range(len(self.kinds))),tuple(bd[g] for g in self.groups)
 def next(self,state,k,a):
  count,bd=state; assert count[k]>0
  cc=list(count);cc[k]-=1
  return tuple(cc),tuple((l+(x*(self.b if a==0 else -4)-min(self.b*x,-4*x)),h+(x*(self.b if a==0 else -4)-max(self.b*x,-4*x))) for (l,h),x in zip(bd,self.kinds[k]))
 def relevant(self,k,bd):
  return any(x and sign(l,h)==None for x,(l,h) in zip(self.kinds[k],bd))
 def recommend(self,fixed,objective='expected'):
  state=self.state(fixed);ans=self.solve(state)
  options=ans[2 if objective=='expected' else 3]
  return [j for j,k in self.kid.items() if k in options and j not in fixed]
def planners(beta):
 return [Planner(beta,g,t) for g,t in COMP]
def priority(fixed,excluded=(),objective='expected'):
 """Use only certified binary decisions to reprioritize, never an unresolved A/B preference."""
 ps=planners(1);bd=bounds(1,fixed)
 best={j for p in ps for j in p.recommend(fixed,objective)}
 gain={j:sum(abs(c)/N[g] for g,c in enumerate(V[j]) if sign(*bd[g]) is None) for j in T}
 return sorted((j for j in T if j not in fixed and j not in excluded),key=lambda j:(j not in best,-gain[j],j))
