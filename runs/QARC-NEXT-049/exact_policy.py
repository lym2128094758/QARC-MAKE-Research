"""Evaluate the exact cost of each scheduling policy under the same fair prior."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from simulate import *
def run(p,name):
 lid=defaultdict(list)
 def rank(j):return {'score_high':P['confidence_rank'][j],'disagreement':P['disagreement'][j]}.get(name,0),-j
 for j in sorted(p.tasks,key=rank,reverse=True):lid[p.kid[j]].append(j)
 @lru_cache(None)
 def rec(state):
  counts,bd=state
  if all(sign(*b)!=None for b in bd):return Fraction(0),0
  opts=[]
  for k,n in enumerate(counts):
   if not n:continue
   val=scores(p,state,k)
   if val is None:continue
   w,ig,gap,e,m=val;j=lid[k][-n]
   weight={'random':0,'score_high':P['confidence_rank'][j],'disagreement':P['disagreement'][j],'width':w,'entropy_gain':ig,'adaptive_gap':gap,'min_mean':e,'min_worst':m}[name]
   opts.append((weight,-j,k,n))
  selected=opts if name=='random' else [max(opts)]
  e=Fraction(0);w=0
  for _,_,k,n in selected:
   for y in (0,1):
    en,mx=rec(p.next(state,k,y))
    e+=n*en;w=max(w,mx)
  return 1+e/(2*sum(x[-1] for x in selected)),1+w
 return rec(p.start)
def main():
 result=[]
 for b in PLAN['cost_beta']:
  ps=planners(b);baseline=sum(p.solve(p.start)[0] for p in ps)
  for m in ['random','score_high','disagreement','width','entropy_gain','adaptive_gap','min_mean','min_worst']:
   v=[run(p,m) for p in ps]
   val=sum(x[0] for x in v);worst=sum(x[1] for x in v)
   assert val>=baseline
   if m=='min_mean':assert val==baseline
   if m=='min_worst':assert worst==sum(p.solve(p.start)[1] for p in ps)
   result.append(dict(beta=b,method=m,expected_exact=str(val),expected=float(val),worst=worst,excess=float(val-baseline)))
  scores.cache_clear()
 write('exact-policy.csv',result)
 print('PASS',len(result),'exact policy evaluations')
if __name__=='__main__':main()
