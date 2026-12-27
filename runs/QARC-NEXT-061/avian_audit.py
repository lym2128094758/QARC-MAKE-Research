"""Public offline replay. Reconstruct every eligibility, alarm, site total, and strict retract set."""
from pathlib import Path
import csv,io,json,hashlib,itertools,sys,collections,gzip,math
from statistics import NormalDist
H=Path(__file__).resolve().parent
S=25<<40;E=S//10;T=S//5
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def put(n,obj):
 path=H/n
 if n.endswith('.csv'):
  a=io.StringIO(newline='');w=csv.DictWriter(a,obj[0],lineterminator='\n');w.writeheader();w.writerows(obj)
  content=a.getvalue()
 else:content=json.dumps(obj,indent=1,allow_nan=False)+'\n'
 if '--check' in sys.argv:assert path.read_text(encoding='utf8')==content,n
 elif path.exists():assert path.read_text(encoding='utf8')==content,n
 else:path.write_bytes(content.encode())
def evaluate():
 plan=json.loads((H/'avian-lock.json').read_bytes())
 z=json.loads((H/'avian-admission.json').read_bytes());assert z['lock']==sha(H/'avian-lock.json')
 score=H/'avian-scores.gz';sites=[];cases=[];total=[]
 for r,p in itertools.zip_longest(map(json.loads,gzip.open(score)),plan['folds']):
  axis=r['axis'];edges=[(axis.index(i),axis.index(j)) for i,j in p['graph']]
  parents,children=map(set,zip(*edges))
  assert not parents&children and len(children)==len(edges)
  assert len(r['scores'])==p['held_sites']*150 and p['fold']==r['fold']
  for site in range(p['held_sites']):
   count=collections.Counter(N=150,D=0,K=0,need=0,positive_edge=0,multi_conflicts=0,some_query_pair=0)
   for i,x in enumerate(r['scores'][150*site:150*(site+1)]):
    assert len(x)==len(axis) and all(0<=u<=S and u%25==0 for u in x)
    q=sorted(range(len(x)),key=lambda j:(-x[j],axis[j]))[:4];Q=set(q)
    def ok(free,fixed):
     # Independent direct upper propagation; single layer only, validated above.
     lo=[max(0,a-T) for a in x];hi=[min(S,a+T) for a in x]
     for j in fixed:lo[j]=hi[j]=x[j]
     for j in free:lo[j]=0;hi[j]=S
     for a,b in edges:hi[b]=min(hi[b],hi[a]+E)
     return all(u<=v for u,v in zip(lo,hi))
    gap=[(a,b,x[b]-x[a]-E) for a,b in edges if x[b]-x[a]>E]
    d=all(g<=2*T for a,b,g in gap)
    active=[{a,b}&Q for a,b,g in gap if g>((a not in Q)+(b not in Q))*T]
    k=d and bool(active) and not set.intersection(*active)
    assert ok([],[])==d
    fixed=ok([],q)
    assert fixed==(not active)
    one=any(ok([j],Q-{j}) for j in q)
    assert (d and not one)==k
    count.update(D=int(d),K=int(k),need=int(d and not fixed),positive_edge=int(bool(gap)),multi_conflicts=int(len(gap)>1),some_query_pair=int(any(a in Q and b in Q for a,b,g in gap)))
    if k:
     costs=[]
     for m in range(16):
      retained={j for pos,j in enumerate(q) if not (m>>pos)&1}
      costs.append(next(perm for perm in range(len(retained)+1) if any(ok(f,retained-set(f)) for f in itertools.combinations(retained,perm))))
     least=min(m.bit_count() for m,c in enumerate(costs) if c<=1)
     masks=[m for m,c in enumerate(costs) if c<=1 and m.bit_count()==least]
     cases.append(dict(fold=r['fold'],site=site,window=i,cost=costs[0],withdraw=least,opt=masks))
   sites.append(dict(fold=r['fold'],site=site,**count))
  this=[s for s in sites if s['fold']==r['fold']]
  total.append(dict(fold=r['fold'],sites=len(this),**{k:sum(x[k] for x in this) for k in count}))
 assert len(sites)==141 and sum(s['N'] for s in sites)==21150
 final={k:sum(x[k] for x in sites) for k in count};a=sum(s['K']>0 for s in sites)
 w=NormalDist().inv_cdf(.975);n=len(sites);p=a/n
 c=(p+w*w/(2*n))/(1+w*w/n);h=w*math.sqrt(p*(1-p)/n+w*w/(4*n*n))/(1+w*w/n)
 result=dict(summary=final,positive_sites=a,site_Wilson=[0. if not a else c-h,c+h],by_fold=total,cases=cases,input_sha=sha(score),lock=sha(H/'avian-lock.json'))
 put('avian-summary.json',result);put('avian-sites.csv',sites)
 print('PASS',final,'positive sites',a,'site Wilson',result['site_Wilson'])
if __name__=='__main__':
 assert __debug__
 evaluate()
