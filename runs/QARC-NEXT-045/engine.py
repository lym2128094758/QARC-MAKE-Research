"""Integer reachability test versus an independent raw-edge interval test. Masks use query order."""
import numpy as np,itertools,collections,json,sys,gzip,csv,hashlib,time
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parent;S=25*2**40;T=S//5;E=S//10
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=1),encoding='utf8')
def write(p,rows):
 with p.open('w',encoding='utf8',newline='') as f:
  w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
def load(p):return json.loads(p.read_bytes())
def gz(p,data):
 with gzip.GzipFile(str(p),'wb',mtime=0) as f:
  for r in data:f.write(json.dumps(r,separators=(',',':')).encode()+b'\n')
def read(p):
 with gzip.open(p) as f:yield from map(json.loads,f)
def paths(ax,edges):
 d=[{} for _ in ax];parents=[[] for _ in ax];depth=[0]*len(ax)
 for a,b in edges:
  parents[b].append(a);depth[b]=max(depth[b],depth[a]+1)
  for v,h in [(a,0),*d[a].items()]:d[b][v]=min(h+1,d[b].get(v,10**6))
 return np.array([(a,b,h) for b,row in enumerate(d) for a,h in row.items()],dtype='int64').T,parents,depth
def enumerate_raw(s,q,edges,b=1,t=T,eps=E):
 roles=[(mask,j) for mask in range(16) for j in ([-1]+([i for i in range(4) if not mask>>i&1] if b else []))]
 lo=np.tile(np.maximum(s-t,0),(len(roles),1));hi=np.tile(np.minimum(s+t,S),(len(roles),1))
 for i,(mask,j) in enumerate(roles):
  fixed=[v for k,v in enumerate(q) if not mask>>k&1 and j!=k]
  lo[i,fixed]=hi[i,fixed]=s[fixed]
  if j>=0:lo[i,q[j]],hi[i,q[j]]=0,S
 for a,c in edges:hi[:,c]=np.minimum(hi[:,c],hi[:,a]+eps)
 for a,c in reversed(edges):lo[:,a]=np.maximum(lo[:,a],lo[:,c]-eps)
 result={}
 for i in np.flatnonzero((lo<=hi).all(1)):
  m,j=roles[i];f=q[j]
  l,u=(int(lo[i,f]),int(hi[i,f])) if j>=0 else (0,0)
  v=min(u,max(l,int(s[f]))) if j>=0 else 0
  # exhibit a full vector by raising the lower envelope at the chosen free coordinate
  w=lo[i].copy()
  if j>=0 and w[f]!=v:
   w[f]=v
   for a,c in reversed(edges):w[a]=max(w[a],w[c]-eps)
  assert (w<=hi[i]).all() and all(w[c]-w[a]<=eps for a,c in edges)
  result[m,j]=(l,u,v)
 return result
def by_paths(s,q,path,t=T,eps=E):
 a,c,h=path;gap=s[c]-s[a]-h*eps;ix=np.flatnonzero(gap>0)
 pos=[(int(a[i]),int(c[i]),int(gap[i])) for i in ix]
 inc=[max([d for u,v,d in pos if z in (u,v)]+[0]) for z in q]
 if any(d>2*t for u,v,d in pos):raise ValueError('outside D')
 cache={}
 for m in range(16):
  F={v for i,v in enumerate(q) if not m>>i&1}
  for j in [-1]+[i for i,v in enumerate(q) if v in F]:
   f=q[j] if j>=0 else -1
   if any(f!=u and f!=v and d>t*((u not in F)+(v not in F)) for u,v,d in pos):continue
   l,u=0,0
   if j>=0:
    u=S
    for i in np.flatnonzero(a==f):
     v=c[i];l=max(l,int(s[v])-int(h[i])*eps-t*(v not in F))
    for i in np.flatnonzero(c==f):
     v=a[i];u=min(u,int(s[v])+int(h[i])*eps+t*(v not in F))
   assert l<=u
   cache[m,j]=(l,u,min(u,max(l,int(s[f]))) if j>=0 else 0)
 return inc,cache
def bits(m):return [i for i in range(4) if m>>i&1]
def solve(s,q,ax,edges,path,t=T,eps=E):
 inc,tab=by_paths(s,q,path,t,eps);raw=enumerate_raw(s,q,edges,1,t,eps)
 assert tab==raw
 return inc,tab
def pick(s,q,ax,inc,tab,b):
 names=[ax[v] for v in q];x=[int(s[v]) for v in q];best={}
 for (m,j),(lo,hi,v) in tab.items():
  if j>=0 and not b:continue
  change=j>=0 and x[j]!=v
  key=(m.bit_count(),int(change),abs(x[j]-v) if change else 0,tuple(sorted(names[i] for i in bits(m))),names[j] if change else '')
  if m not in best or key<best[m][0]:best[m]=(key,j if change else -1,v if change else 0)
 if not best:return None
 r=min(m.bit_count() for m in best);opts=sorted(m for m in best if m.bit_count()==r)
 def choose(fn):return min(opts,key=lambda m:(fn(m),best[m][0]))
 def prefix(order):
  m=0
  for j in order:
   if m in best:break
   m|=1<<j
  assert m in best;return m
 a=dict(exact=choose(lambda m:0),score=choose(lambda m:sum(x[i] for i in bits(m))),gap=choose(lambda m:-sum(inc[i] for i in bits(m))),regret=choose(lambda m:max((m&~z).bit_count() for z in opts)),lowest=prefix(sorted(range(4),key=lambda i:(x[i],names[i]))),violation=prefix(sorted(range(4),key=lambda i:(-inc[i],x[i],names[i]))))
 uniform=[prefix(order) for order in itertools.permutations(range(4))]
 return dict(r=r,opt=opts,act=a,draws=uniform,edits={str(m):list(best[m][1:]) for m in best})
def study(path,out):
 start=time.time();archive=load(path/'graphs.json');cache={k:paths(*v) for k,v in archive.items()};result=[];n=0
 for v in read(path/'contracts.gz'):
  ds=v['axis'];ax,edges=archive[ds];d,parents,depth=cache[ds]
  s=np.array(v.pop('s'),dtype='int64');q=v['q'];n+=1
  inc,tab=solve(s,q,ax,edges,d)
  for b in [0,1]:
   res=pick(s,q,ax,inc,tab,b);ref=v.get('ref',{}).get(str(b),{})
   for k,m in ref.items():assert res['act'][k]==m,(v['key'],b,k,m,res['act'])
   row={k:z for k,z in v.items() if k!='ref'}
   row.update(b=b,x=s[q].tolist(),inc=inc,depth=max(depth[i] for i in q),multi=sum(len(parents[i])>1 for i in q),**res)
   result.append(row)
 gz(out/'decisions.gz',result);print('verified all 48 raw roles, path boxes, witnesses',n,'contracts',len(result),'seconds',time.time()-start)
if __name__=='__main__':study(H,H)
