"""Pre-specified exploratory risk, not annotation outcomes. All masks in top-score order."""
from pathlib import Path
import sys,os,csv,time,json,hashlib,gzip,collections,itertools,functools
import numpy as np
from scipy.optimize import linprog
D=Path(__file__).resolve().parent;R=D.parent;P=R/'QARC-NEXT-075'
sys.path.insert(0,str(R/'QARC-NEXT-089'))
from noise import loss,solve,lp,brief,F
grid=[0,.1,.2,.249,.25,.251,.3,.4,.49,.5]
def read(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def write(p,z):
 with p.open('w',encoding='utf8',newline='') as f:
  w=csv.DictWriter(f,list(z[0]),lineterminator='\n');w.writeheader();w.writerows(z)
@functools.cache
def canonical(A,k):
 bits=[j for j in range(k) if len({x>>j&1 for x in A})>1]
 n=len(bits)
 if not n:return (),()
 # permutation sends local canonical coordinates to original
 return min((tuple(sorted(sum((x>>j&1)<<i for i,j in enumerate(t)) for x in A)),t) for t in itertools.permutations(bits))
def policy(L,e,idx,mode,cost=0):
 k=len(idx);m=L.shape[1];n=len(L);p=np.array([np.where(np.arange(n)>>j&1,e,1-e) for j in idx])
 M=np.column_stack([a[:,None]*L for w in p for a in (w,1-w)])
 # Equal mass on the two answer branches of each root query. One mass counted once.
 eq=np.zeros((k+1,2*k*m));b=np.zeros(k+1);b[-1]=1
 for i in range(k):
  eq[i,i*2*m:i*2*m+m]=1;eq[i,i*2*m+m:(i+1)*2*m]=-1;eq[-1,i*2*m:i*2*m+m]=1
 if mode=='uniform':eq=np.eye(2*k).repeat(m,axis=1);b=np.ones(2*k)/k
 z=linprog([0.]*(2*k*m)+[1],np.c_[M,-np.ones(n)],np.zeros(n),np.c_[eq,np.zeros(len(b))],b)
 assert z.success
 return z.fun,brief(z.x[:-1]),brief(-z.ineqlin.marginals)
def calc(A,n):
 L=loss(A,n);m=len(A);base,p,q=lp(L,m,1)
 result=dict(A=A,n=n,base=base,p=brief(p),q=brief(q),positions=[],hidden={},uniform={})
 for j in range(n):
  pos={}
  for e in grid:
   v,x,y=solve(L,j,e);pos[str(e)]=[v,brief(x),brief(y)]
  lo=0.;hi=.5
  if pos['0'][0]>=base-1e-9:hi=0.
  else:
   for _ in range(19):
    mid=(lo+hi)/2
    if solve(L,j,mid)[0]<base-1e-9:lo=mid
    else:hi=mid
  pos['numerical_bracket']=[lo,hi];result['positions'].append(pos)
 for e in grid:
  for mode in ('hidden','uniform'):result[mode][str(e)]=policy(L,e,range(n),mode)
 return result
@functools.cache
def fulluniform(A,k):
 return policy(loss(A,k),.1,range(k),'uniform')[0]/k
def main():
 start=time.monotonic();games=json.loads((P/'games.json').read_bytes());rows=read(P/'rows.csv');old={x['game']:x for x in read(R/'QARC-NEXT-077/onebit.csv')}
 cache={};mapping={};folder=D/'cert';folder.mkdir(exist_ok=True)
 for name,g in games.items():
  A,order=canonical(tuple(g['A']),g['k']);cid='.'.join(map(str,A))
  mapping[name]=[cid,order]
  if not A or cid in cache:continue
  f=folder/(hashlib.sha256(cid.encode()).hexdigest()[:16]+'.json')
  if not f.exists():
   t=time.monotonic();z=calc(A,len(order));f.with_suffix('.tmp').write_text(json.dumps(z,separators=(',',':')));f.with_suffix('.tmp').replace(f)
   print(len(cache),len(A),len(order),round(time.monotonic()-t,3),flush=True)
  cache[cid]=json.loads(f.read_bytes())
 (D/'mapping.json').write_text(json.dumps(mapping))
 keys={};aux={}
 for st in ['045','050']:
  G=json.loads((R/('QARC-NEXT-'+st)/'graphs.json').read_bytes())
  for ii,x in enumerate(map(json.loads,gzip.open(R/('QARC-NEXT-'+st)/'contracts.gz'))):
   ref=st+'-'+str(ii);keys[ref]=st+'-'+x['key'];labels,edges=G[x['axis']];s=np.array(x['s'])/(25*2**40)
   ix=sorted(range(len(s)),key=lambda i:(-s[i],labels[i]))[:6];degree=collections.Counter();gap=collections.defaultdict(float)
   for a,b in edges:
    for u in (a,b):degree[u]+=1;gap[u]=max(gap[u],s[b]-s[a]-.1)
   aux[ref]=[[float(s[i]),degree[i],float(gap[i])] for i in ix]
 assert len(set(keys.values()))==835
 out=[];profiles=[]
 for r in rows:
  k=int(r['k']);cid,o=mapping[r['game']];base=float(F(r['optimal']));ref=r['ref'];meta=aux[ref][:k];n=len(o)
  z=cache.get(cid);assert abs(base-(z['base']/k if z else 0))<1e-8
  if z:assert abs(max(base-x['0'][0]/k for x in z['positions'])-float(F(old[r['game']]['gain'])))<1e-8
  th=[z['positions'][o.index(j)]['numerical_bracket'][0] if j in o else 0 for j in range(k)]
  a=dict(ref=ref,image=keys[ref],model=r['model'],axis=r['axis'],cohort=r['cohort'],k=k,b=r['b'],m=r['m'],game=r['game'],structure=cid or 'unique',base=base,critical_lo=max(th),thresholds=' '.join(map(str,th)),gap=r['gap'])
  for e in grid:
   v=[z['positions'][o.index(j)][str(e)][0]/k if j in o else base for j in range(k)]
   best=min(v);worst=max(v);hidden=z['hidden'][str(e)][0]/k if z else base
   assert -1e-7<=hidden<=best+1e-7 and worst<=base+1e-7
   a['gain'+str(e)]=max(0.,base-best);a['hidden'+str(e)]=max(0.,base-hidden)
   if e==.1:
    a.update(best=' '.join(str(j) for j in range(k) if v[j]<best+1e-8),worst=' '.join(str(j) for j in range(k) if v[j]>worst-1e-8),worst_risk=worst,forced_cost_limit=max(0.,base-hidden))
    rank=lambda f:min(range(k),key=lambda i:f(meta[i]))
    # public uniform random query: truth chosen after index, no pooling across indices
    uniform=(z['uniform'][str(e)][0]*n/k**2+(k-n)*base/k if z else base)
    a.update(deprecated_reduction=uniform,random_public=sum(v)/k,random_hidden=fulluniform(tuple(games[r['game']]['A']),k) if z else base,low_score=v[rank(lambda x:x[0])],threshold=v[rank(lambda x:abs(x[0]-.5))],violation=v[rank(lambda x:-x[2])],degree=v[rank(lambda x:-x[1])],best_public=best,optimal_hidden=hidden,forced_or_stop01=min(base,hidden+.01))
  out.append(a)
 write(D/'conditions.csv',out)
 multi=[x for x in out if int(x['m'])>1];assert len(multi)==2881 and len(out)==7536
 for dim in ['all','model','axis','cohort','k','b','structure','image','stage']:
  groups=collections.defaultdict(list)
  for a in multi:groups[a['ref'][:3] if dim=='stage' else a.get(dim,'all')].append(a)
  for val,g in groups.items():
   by=collections.defaultdict(list)
   for x in g:by[x['image']].append(x)
   record=dict(dim=dim,value=val,N=len(g),images=len(by),positive01=sum(x['gain0.1']>1e-8 for x in g),hidden_strict=sum(x['hidden0.1']>x['gain0.1']+1e-8 for x in g))
   for col in ['base','random_public','random_hidden','low_score','threshold','violation','degree','best_public','optimal_hidden','forced_or_stop01']+['gain'+str(e) for e in grid]+['hidden'+str(e) for e in grid]:
    record[col]=sum(sum(x[col] for x in l)/len(l) for l in by.values())/len(by)
   profiles.append(record)
 write(D/'groups.csv',profiles)
 print(len(out),len(multi),len(cache),len(keys),len(set(keys.values())),time.monotonic()-start,flush=True)
if __name__=='__main__':main()

