"""Independent masked-path enumeration, uniform semantic regret and binary channel LP."""
from pathlib import Path
import json,hashlib,csv,sys,collections,itertools,math,gzip,io
from fractions import Fraction as F
from functools import lru_cache
import numpy as np
from scipy.optimize import linprog
H=Path(__file__).resolve().parent;S=25*(1<<40);T=S//5;E=S//10
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def put(name,b):
 p=H/name
 if '--check' in sys.argv:assert p.read_bytes().replace(b'\r\n',b'\n')==b,name
 elif p.exists():assert p.read_bytes().replace(b'\r\n',b'\n')==b,name
 else:p.write_bytes(b)
def paths(n,edges):
 kids=[[] for j in range(n)]
 for u,v in edges:kids[u].append(v)
 for a in range(n):
  dist={a:0};q=[a]
  for j in q:
   for v in kids[j]:
    if v not in dist:
     dist[v]=dist[j]+1;q.append(v);yield a,v,dist[v]
def families(gaps,q):
 k=len(q);bits={x:1<<i for i,x in enumerate(q)}
 constraints=[]
 for a,b,g in gaps:
  mask=bits.get(a,0)|bits.get(b,0)
  n=(g-1)//T+1-(2-mask.bit_count())
  if n>0:constraints.append((mask,n))
 if not constraints:return [(0,)]*4
 A=[[] for _ in range(4)];best=[k+1]*4
 for r in sorted(range(1<<k),key=int.bit_count):
  sz=r.bit_count()
  if sz>best[0]:break
  needs={m for m,n in constraints if (m&r).bit_count()<n}
  for b in range(4):
   if sz>best[b]:break
   if not needs or any(all(m&e for m in needs) for e in range(1<<k) if not e&r and e.bit_count()<=b):
    if best[b]>sz:A[b]=[];best[b]=sz
    A[b].append(r)
 return list(map(tuple,A))
def loss(k,A,y):return [k-(a^y).bit_count() for a in A]
@lru_cache(None)
def game(k,A):
 if len(A)==1:return 0.,0.,0.,0.,'NA'
 m=len(A);z=np.array([loss(k,A,y) for y in range(1<<k)]);z=(z-z.min(axis=1,keepdims=True))/k
 def solve(M):
  W=np.column_stack((M,-np.ones(len(M))));res=linprog([0]*(W.shape[1]-1)+[1],A_ub=W,b_ub=np.zeros(len(M)),A_eq=[[1]*(W.shape[1]-1)+[0]],b_eq=[1]);assert res.success
  assert abs((M@res.x[:-1]).max()-res.fun)<1e-8 and abs(((-res.ineqlin.marginals)@M).min()-res.fun)<1e-8
  return res.fun
 b=solve(z);gains=[]
 for e in (0.,.25):
  arr=[]
  for j in range(k):
   p=np.array([(1-e if y>>j&1 else e) for y in range(1<<k)])[:,None,None]
   arr.append(b-solve((p*z[:,:,None]+(1-p)*z[:,None,:]).reshape(1<<k,-1)))
  gains.append(arr)
 return *(round(x,10) for x in (z.mean(1).max(),b,max(gains[0]),max(gains[1]))),'.'.join(str(i) for i,v in enumerate(gains[1]) if abs(v-max(gains[1]))<1e-8)
def wilson(k,n):
 if not n:return None
 z=1.959963984540054;p=k/n;d=1+z*z/n;m=(p+z*z/(2*n))/d;r=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
 return [max(0.,m-r),min(1.,m+r)]
def run(domain):
 p=H/(domain+'.json.gz');z=json.load(gzip.open(p));axis=z['axis'];dist=list(paths(len(axis),z['edges']))
 out=[];count=collections.Counter();new=set();gain=set();g25=set();u=set();actual=collections.Counter()
 for item in z['rows']:
  s=item['s'];rank=item['rank'];known=item['known'];assert len(s)==len(axis) and all(0<=x<=S and x%25==0 for x in s)
  gaps=[(a,b,s[b]-s[a]-d*E) for a,b,d in dist if s[b]-s[a]>d*E]
  eligible=not any(x>2*T for a,b,x in gaps)
  count['N']+=1;count['D']+=eligible
  if not eligible:continue
  for k in (4,5,6):
   q=sorted(range(len(s)),key=lambda j:(-s[j],axis[j]))[:k];A=families(gaps,q)
   if k==4:
    count['K4']+=A[1]!=(0,);continue
   ys=[y for y in range(1<<k) if all(str(v) not in known or known[str(v)]==(y>>j)&1 for j,v in enumerate(q))]
   for b,f in enumerate(A):
    unif,base,v0,v25,pos=game(k,f)
    if len(f)>1:
     new.add(rank);count['multi']+=1
     if unif-base>1e-8:u.add(rank);count['strict']+=1
     if v0>1e-8:gain.add(rank);count['v0']+=1
     if v25>1e-8:g25.add(rank);count['v25']+=1
     values=[F(sum(c)-len(f)*min(c),len(f)*k) for y in ys for c in [loss(k,f,y)]]
     actual['identified']+=min(values)==max(values);actual['necessary_positive']+=min(values)>0
    else:values=[0]
    out.append(dict(rank=rank,k=k,b=b,query='.'.join(map(str,q)),actions='.'.join(map(str,f)),m=len(f),R_uniform=unif,R_opt=base,best_gain0=v0,best_gain25=v25,best_bits25=pos,completions=len(ys),uniform_regret_min=min(values),uniform_regret_max=max(values)))
 summary=dict(score_sha=digest(p),N=count['N'],D=count['D'],K4=count['K4'],conditions=len(out),multiple=count['multi'],strict=count['strict'],V0=count['v0'],V25=count['v25'],unique_multiple=len(new),unique_strict=len(u),unique_V0=len(gain),unique_V25=len(g25),identified_multi=actual['identified'],necessary_positive=actual['necessary_positive'],wilson_multiple_per_admitted=wilson(len(new),count['N']),wilson_K4_per_eligible=wilson(count['K4'],count['D']))
 print(domain,summary,flush=True)
 buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=list(out[0]),lineterminator='\n');w.writeheader();w.writerows(out);put(domain+'-rows.csv',buf.getvalue().encode());put(domain+'-summary.json',(json.dumps(summary,indent=1)+'\n').encode())
if __name__=='__main__':
 for name in ('visual','audio'):
  if (H/(name+'.json.gz')).exists():run(name)
  elif '--check' in sys.argv:raise FileNotFoundError(name)

