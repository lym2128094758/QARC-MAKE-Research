"""Simulated binary responses only. Work with anonymous incidence, never annotations."""
import sys,json,csv,time,gzip,random,itertools as it,math
from collections import Counter,defaultdict
from pathlib import Path
from functools import lru_cache
sys.path.insert(0,str(Path(__file__).resolve().parent))
from engine import *
def write(name,items):
 with (H/name).open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,list(items[0]));w.writeheader();w.writerows(items)
def exhaustive(p):
 """No pooling of identical tasks. Independent verification on small real components."""
 @lru_cache(None)
 def rec(z):
  b=bounds(p.beta,dict(z))
  if all(sign(*b[g])!=None for g in p.groups):return Fraction(0),0
  e=[];w=[]
  for j in set(p.tasks)-dict(z).keys():
   l,h=[rec(tuple(sorted(z+((j,v),)))) for v in (0,1)]
   e.append(1+(l[0]+h[0])/2);w.append(1+max(l[1],h[1]))
  return min(e),min(w)
 return rec(())
def constrained(beta,fixed,links):
 bd=bounds(beta,fixed)
 linked=sorted({j for e in links for j in e}-fixed.keys())
 ranges=[]
 for ys in it.product((0,1),repeat=len(linked)):
  v=fixed|dict(zip(linked,ys))
  if all(v[x]<=v[y] for x,y in links):ranges.append(bounds(beta,v))
 assert ranges
 return [(min(x[g][0] for x in ranges),max(x[g][1] for x in ranges)) for g in range(len(G))]
def cert(beta,depth=True):
 out=[];by=[]
 for fixed,links,name in [({},[],'primary'),(dict.fromkeys(P['caption_food_sensitivity'],1),[],'food_text_only'),(dict.fromkeys(P['ancestor_sensitivity'],1),P['child_to_parent_sensitivity'],'conditional_ancestry')]:
  for g,(l,h) in enumerate(constrained(beta,fixed,links)):
   out.append(dict(beta=beta,group=G[g]['group'],scope=name,lo=l/(4*N[g]),hi=h/(4*N[g]),direction=sign(l,h),width=(h-l)/(4*N[g])))
 ps=planners(beta)
 for p in ps:
  x,w,_,_=p.solve(p.start)
  if len(p.tasks)<=7 and depth:assert (x,w)==exhaustive(p)
  by.append(dict(beta=beta,groups='|'.join(G[g]['group'] for g in p.groups),tasks=len(p.tasks),expected=str(x),mean=float(x),worst=w,states=p.solve.cache_info().currsize))
 return out,by,ps
def info(l,h,unit):
 # Endpoints are attainable because the signs are independent. Under fair labels the
 # probability masses of possible sums follow a shifted binomial distribution.
 n=(h-l)//unit
 probs=Counter()
 for i in range(n+1):
  v=l+i*unit;probs[(v>0)-(v<0)]+=math.comb(n,i)/2**n
 return -sum(z*math.log2(z) for z in probs.values())
@lru_cache(None)
def scores(p,state,k):
 cnt,bds=state;now=[i for i,(l,h) in enumerate(bds) if sign(l,h)==None and p.kinds[k][i]]
 if not now:return None
 w=sum(1/N[p.groups[i]] for i in now);b=p.b;unit=4+b
 sons=[p.next(state,k,a)[1] for a in (0,1)]
 gain=sum(info(*bds[i],unit)-sum(info(*s[i],unit) for s in sons)/2 for i in now)
 gap=sum(1/((bds[i][1]-bds[i][0])/unit) for i in now)
 ex,mm=p.solve(state)[2:]
 return w,round(gain,12),gap,int(k in ex),int(k in mm)
def simulate(p,method,bits,tie):
 state=p.start;anyleft=set(p.tasks);reads=[]
 while not all(sign(l,h)!=None for l,h in state[1]):
  actions=[]
  for j in anyleft:
   sc=scores(p,state,p.kid[j])
   if sc is None:continue
   w,ig,gap,ex,mm=sc
   value={'random':tie[j],'score_high':P['confidence_rank'][j],'disagreement':P['disagreement'][j],'width':w,'entropy_gain':ig,'adaptive_gap':gap,'min_mean':ex,'min_worst':mm}[method]
   actions.append((value,-j,j))
  j=max(actions)[-1]
  state=p.next(state,p.kid[j],bits[j]);anyleft.remove(j);reads.append(j)
 return reads,state[1]
def main():
 t=time.perf_counter();metrics=[];stat=[];detail=[];summary=[]
 modes=['random','score_high','disagreement','width','entropy_gain','adaptive_gap','min_mean','min_worst']
 with gzip.GzipFile(str(H/'simulation.jsonl.gz'),'wb',mtime=0) as f:
  for beta in PLAN['cost_beta']:
   x,y,ps=cert(beta);metrics.extend(x);stat.extend(y)
   exp=sum(Fraction(a['expected']) for a in y);worst=sum(a['worst'] for a in y)
   for g,v in enumerate(A):
    tasks=tuple(j for j in T if v[j]);p=Planner(beta,(g,),tasks)
    e,w,_,_=p.solve(p.start)
    detail.append(dict(group=G[g]['group'],beta=beta,exact_difference=len(tasks),expected_sign_queries=float(e),worst_sign_queries=w))
   sums=defaultdict(list)
   for seed in range(49001,50001):
    rng=random.Random(seed);bits=[rng.randrange(2) for j in T];tie=rng.sample(list(T),len(T));truth=bounds(beta,dict(enumerate(bits)))
    for method in modes:
     asked=[];signs=[]
     for p in ps:
      js,z=simulate(p,method,bits,tie);asked+=js
      for g,b in zip(p.groups,z):
       assert sign(*b)==sign(*truth[g]) and sign(*b)!=None
     assert len(set(asked))==len(asked)
     if method=='min_worst':assert len(asked)<=worst
     sums[method].append(len(asked))
     f.write((json.dumps([beta,seed,method,asked],separators=(',',':'))+'\n').encode())
   for name,v in sums.items():
    summary.append(dict(beta=beta,method=name,draws=len(v),minimum=min(v),mean=sum(v)/len(v),worst_seen=max(v),exact_expected_optimum=float(exp),minimax_optimum=worst,wrong=0))
   print(beta,float(exp),worst,sum(a['states'] for a in y),flush=True);scores.cache_clear()
 write('estimates.csv',metrics);write('components.csv',stat);write('sign.csv',detail);write('simulation.csv',summary)
 print('simulated only',sum(v['draws'] for v in summary),'paths. elapsed',round(time.perf_counter()-t,2))
if __name__=='__main__': main()
