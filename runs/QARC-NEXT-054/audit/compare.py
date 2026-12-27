"""Independent cross-file audit, exact arithmetic on truth assignments, no code dependencies."""
from pathlib import Path
from collections import defaultdict,Counter
from fractions import Fraction
import csv,sys,itertools as it,gzip,json,time,math,hashlib
import numpy as np
H=Path(__file__).resolve().parent;R=H.parents[1]
def rows(f):
 with gzip.open(f) as u:yield from map(json.loads,u)
def tab(p):
 with p.open(encoding='utf-8-sig') as f:yield from csv.DictReader(f)
def equal(x,y):
 if x in (None,'') or y in (None,''):assert x in (None,'') and y in (None,''),(x,y)
 else:assert abs(float(x)-float(y))<1e-11,(x,y)
def verify(n):
 t0=time.perf_counter()
 H1=R/('QARC-NEXT-'+n)
 d=list(rows(H1/'decisions.gz'));graphs=json.loads((H1/'graphs.json').read_bytes())
 edges={}
 for ax,(labels,links) in graphs.items():
  parents=[set() for _ in labels]
  for k,j in links:parents[j].add(k)
  while True:
   new=[s.union(*(parents[i] for i in s)) for s in parents]
   if new==parents:break
   parents=new
  edges[ax]=parents
 f=R/'QARC-NEXT-047'/(n+'-risk.gz');w=R/'QARC-NEXT-052'/(n+'-estimates.csv')
 stream=iter(rows(f));sums=defaultdict(list);count=0;fixed=0;contracts=0;test=0
 for index,x in enumerate(d):
  ax=x['axis'];q=x['q'];y=x['y'];eg=edges[ax]
  alternatives={k:[v] for k,v in x['act'].items()};alternatives['uniform_opt']=x['opt'];alternatives['uniform24']=x['draws']
  masks=set(it.chain.from_iterable(alternatives.values()))
  alltruth=list(it.product(*[([z] if z>=0 else [0,1]) for z in y]))
  strict=[l for l,row in enumerate(alltruth) if not any(j in eg[k] and row[a]<row[b] for a,j in enumerate(q) for b,k in enumerate(q))]
  base=x['act']['exact']
  for cost in (1,2,4,8,16):
   z=next(stream);assert z['c']*4==cost and z['i']==index and z['worlds']==len(alltruth) and z['strict_worlds']==len(strict)
   # integers in units of 1/16; average a deployment lottery BEFORE choosing the adverse world.
   losses={m:[sum(4*v if m//(2**i)%2 else cost*(1-v) for i,v in enumerate(row)) for row in alltruth] for m in masks}
   oracle=[min(r) for r in zip(*(losses[m] for m in x['opt']))];pessimal=[max(r) for r in zip(*(losses[m] for m in x['opt']))]
   assert [16*v for v in z['oracle']]==[min(oracle),max(oracle)] and [16*v for v in z['bad']]==[min(pessimal),max(pessimal)]
   informed={m:max(v-o for v,o in zip(losses[m],oracle)) for m in x['opt']};assert informed[z['with_annotations']]==min(informed.values())
   for method,opts in alternatives.items():
    nopt=len(opts);take=[sum(v) for v in zip(*(losses[m] for m in opts))];scale=16*nopt
    dif=[v-nopt*b for v,b in zip(take,losses[base])]
    valid=[dif[l] for l in strict]
    regret=max(v-nopt*o for v,o in zip(take,oracle))
    expected=[min(take),max(take),min(dif),max(dif),regret,min(valid,default=None),max(valid,default=None),max(dif)-min(dif)]
    for observed,value in zip(z['out'][method],expected,strict=True):equal(observed,value/scale if value!=None else None)
    cnt=sum(m.bit_count() for m in opts)
    sums[x['group'],ax,x['model'],x['b'],cost,method].append((x['key'],[v/scale if v is not None else None for v in expected],cnt/nopt,any(m!=base for m in opts),min(oracle)/16,max(oracle)/16))
    count+=1
    if cost==4 and not strict:fixed+=1
   contracts+=1
 assert next(stream,None) is None
 # Use bootstrap count weights instead of the generator's 3-dimensional gather.
 cache={}
 for r in tab(w):
  k=r['group'],r['axis'],r['model'],int(r['b']),round(4*float(r['c'])),r['method']
  ar=sums.pop(k);N=len(ar);assert len({v[0] for v in ar})==N and int(r['N'])==N
  vec=np.asarray([v[1] for v in ar],float)
  for j,name in enumerate(['risk_lo','risk_hi','paired_lo','paired_hi','mean_worst_regret','strict_lo','strict_hi']):
   z=[float(x) for x in vec[:,j] if not np.isnan(x)];equal(r[name],math.fsum(z)/len(z) if z else None)
  if N not in cache:
   rng=np.random.default_rng(52044)
   cache[N]=np.array([np.bincount(row,minlength=N) for row in rng.integers(0,N,(4000,N))],float)
  lb=vec[:,2];ub=vec[:,3]
  q=np.percentile(cache[N]@vec[:,2:4]/N,[2.5,97.5],axis=0)
  equal(r['outer025'],q[0,0]);equal(r['outer975'],q[1,1])
  a=int((ub< -1e-12).sum());b=int((lb>1e-12).sum())
  for j,v in {'different':sum(z[3] for z in ar),'identified_differences':sum(z[3] and abs(z[1][2]-z[1][3])<1e-12 for z in ar),'wins':a,'losses':b,'unresolved':sum(abs(lb-ub)>1e-12),'strict_N':sum(~np.isnan(vec[:,5])),'withdraw':math.fsum(v[2] for v in ar)/N,'coverage':1-math.fsum(v[2] for v in ar)/(4*N),'oracle_lo':math.fsum(v[4] for v in ar)/N,'oracle_hi':math.fsum(v[5] for v in ar)/N,'p_sign_descriptive':min(1,2*sum(math.comb(a+b,k) for k in range(min(a,b)+1))/2**(a+b)) if a+b else None}.items():equal(r[j],v)
  test+=1
 assert not sums
 print(json.dumps(dict(receipt='PASS',dataset=n,budget_records=len(d),joint_truth_tables=contracts,method_intervals=count,empty_strict_truth_tables_at_cost1=fixed//8,stats_rows=test,bootstrap_resamples=4000,files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (f,w)},seconds=round(time.perf_counter()-t0,3)),indent=1))
if __name__=='__main__':verify(sys.argv[1])
