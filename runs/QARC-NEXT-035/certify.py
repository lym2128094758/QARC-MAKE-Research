"""Compare finite label certificates with brute force and a HiGHS integer model; labels are deliberately simulated."""
from pathlib import Path
from itertools import product,combinations
from scipy.optimize import milp, LinearConstraint,Bounds
import numpy as np,sys,csv,gzip,json,collections,time
H=Path(__file__).resolve().parent
def brute(w,fixed):
 for k in range(len(w)+1):
  if any((fixed+sum(w[i] for i in ix)>sum(abs(v) for j,v in enumerate(w) if j not in ix)) or (fixed+sum(w[i] for i in ix)<-sum(abs(v) for j,v in enumerate(w) if j not in ix)) or k==len(w) for ix in combinations(range(len(w)),k)):return k
def oracle(w,f):
 a=np.array(w);full=f+sum(w)
 if full==0:return len(w)
 gain=abs(a)+np.sign(full)*a
 required=sum(abs(a))-np.sign(full)*f+1
 opt=milp(np.ones(len(a)),integrality=np.ones(len(a)),bounds=Bounds(0,1),constraints=LinearConstraint(gain,required,np.inf))
 assert opt.success
 k=int(np.flatnonzero(np.r_[0,np.cumsum(np.sort(gain)[::-1])]>=required)[0])
 assert k==round(opt.fun) and abs(opt.fun-k)<1e-7
 return k
t=time.time();n=0
for w in product([-2,-1,1,2],repeat=3):
 for c in [-3,0,3]:
  assert oracle(w,c)==brute(w,c)
  n+=1
cases=collections.defaultdict(list)
for row in map(json.loads,gzip.open(H.parent/'QARC-NEXT-034/positions.jsonl.gz')):cases[row['g']].append(row)
real=[]
for g,v in cases.items():
 for m in ['lowest','random50','violation']:
  d=[];fixed=0
  for x in v:
   for j,y in enumerate(x['y']):
    a=50*x['ret']['exact'][0][j]-round(50*np.mean(x['ret'][m],axis=0)[j])
    if y>=0:fixed+=(1-2*y)*a
    elif a:d.append(a)
  if not d:continue
  w=(np.array(d)*(1-2*np.random.default_rng(35001).integers(0,2,len(d)))).tolist()
  k=oracle(w,fixed)
  if len(w)<=15:assert brute(w,fixed)==k
  real.append([g,m,len(w),k])
print('brute synthetic checks',n,'real coefficient groups, simulated unknowns',len(real),'elapsed',time.time()-t)
(H/'milp.json').write_text(json.dumps(dict(simulation=True,small=n,cases=real),indent=2))
