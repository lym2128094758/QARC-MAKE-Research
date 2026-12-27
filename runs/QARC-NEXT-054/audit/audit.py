"""Internal independent check. No imports from the generator or the other analyzers.
Eliminate background nodes by the min-plus Schur complement on raw constraint edges.
"""
import sys,csv,json,itertools as it,gzip,math,hashlib,time,os,collections as co,functools
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
H=Path(__file__).resolve().parent;R=H.parents[1]
S=25*(1<<40);tau=S//5;eps=S//10
if not __debug__:raise RuntimeError('Do not use -O')
def read(f):return json.loads(f.read_bytes())
def stream(f):
 with gzip.open(f,'rb') as rows:yield from map(json.loads,rows)
def csvread(f):
 with f.open(encoding='utf-8-sig',newline='') as rows:yield from csv.DictReader(rows)
def sha(f):
 with f.open('rb') as u:return hashlib.file_digest(u,'sha256').hexdigest()
def pack(I):return sum(2**i for i in I)
U=frozenset(range(4));sets=[frozenset(v) for i in range(5) for v in it.combinations(U,i)]
roles=[(m,j) for m in sets for j in [None,*sorted(U-m)]]
assert len(roles)==48
class Raw:
 def __init__(self,labels,links):
  self.v=labels;self.n=n=len(labels);assert n==len(set(labels))
  self.edges=[tuple(z) for z in links];assert len(set(self.edges))==len(self.edges)
  self.src=[set() for _ in labels];self.dst=[set() for _ in labels]
  for i,j in self.edges:self.src[j].add(i);self.dst[i].add(j)
  @functools.lru_cache(None)
  def depth(i):return 1+max((depth(k) for k in self.src[i]),default=-1)
  self.depth=[depth(i) for i in range(n)]
  self.many=[len(p)>1 for p in self.src]
  self.c=csr_matrix(([-1.,1.]*len(links),([i for i in range(len(links)) for _ in range(2)],[j for r in links for j in r])),shape=(len(links),n))
 @functools.lru_cache(None)
 def dists(self,u,reverse):
  z=self.src if reverse else self.dst
  d={u:0};fifo=co.deque([u])
  while fifo:
   i=fifo.popleft()
   for j in z[i]:
    if j not in d:d[j]=d[i]+1;fifo.append(j)
  return list(d.items())
 def violation(self,s,j):
  return max((s[k]-s[j])*(1-2*rev)-eps*d for rev in [0,1] for k,d in self.dists(j,rev))
 def eliminate(self,s,q):
  # x_j - x_i <= b. Node n is the reference 0. Query bounds are inserted after elimination.
  n=self.n;src=[{} for _ in range(n+1)];dst=[{} for _ in range(n+1)]
  def put(i,j,b):
   if i==j:assert b>=0,'unavoidable negative cycle';return
   if j not in dst[i] or b<dst[i][j]:dst[i][j]=src[j][i]=b
  for i,j in self.edges:put(i,j,eps)
  nuisance=sorted(set(range(n))-set(q),key=lambda i:self.v[i])
  for i in nuisance:
   put(n,i,min(S,s[i]+tau));put(i,n,-max(0,s[i]-tau))
  for k in nuisance:
   for i,l in src[k].items():
    for j,r in dst[k].items():put(i,j,l+r)
   for i in src[k]:del dst[i][k]
   for j in dst[k]:del src[j][k]
  nodes=[*q,n];inf=1<<55
  M=np.array([[0 if a==b else dst[a].get(b,inf) for b in nodes] for a in nodes],dtype=np.int64)
  z=np.tile(M,(len(roles),1,1))
  for i,j in enumerate(q):
   radius=np.array([S if e==i else tau if i in m else 0 for m,e in roles],dtype=np.int64)
   z[:,4,i]=np.minimum(z[:,4,i],np.minimum(S,s[j]+radius))
   z[:,i,4]=np.minimum(z[:,i,4],np.minimum(0,radius-s[j]))
  for k in [4,1,3,0,2]:
   z=np.minimum(z,z[:,:,k,None]+z[:,None,k,:])
  valid=(np.diagonal(z,axis1=1,axis2=2)>=0).all(1)
  table={}
  for i,(m,j) in enumerate(roles):
   if not valid[i]:continue
   if j is None:table[m,j]=(0,0,0)
   else:
    low=-int(z[i,j,4]);high=int(z[i,4,j]);assert 0<=low<=high<=S
    table[m,j]=(low,high,sorted([low,high,s[q[j]]])[1])
  return table
 def check_lp(self,s,q,tab):
  # Integer RHS exactly representable in binary64. Total unimodularity ensures integer endpoints.
  for m,j in roles:
   b=np.array([[max(0,v-tau),min(S,v+tau)] for v in s],float)
   for i in U-m:b[q[i]]=(0,S) if i==j else (s[q[i]],s[q[i]])
   c=np.zeros(self.n)
   if j!=None:c[q[j]]=1
   def solve(c):return linprog(c,A_ub=self.c,b_ub=np.full(self.c.shape[0],eps),bounds=b,method='highs')
   a=solve(c);assert a.status in (0,2),a.message
   assert a.success==((m,j) in tab)
   if not a.success:continue
   l,h,x=tab[m,j];assert abs(a.fun-l)<.001
   if j!=None:
    d=solve(-c);assert d.success and abs(d.fun+h)<.001
    b[q[j]]=x;w=solve(c);assert w.success
    assert np.max(self.c@w.x)<=eps and (w.x>=b[:,0]).all() and (w.x<=b[:,1]).all()
def policies(s,q,g,inc,tab,b):
 names=[g.v[j] for j in q];x=[s[j] for j in q]
 edits={}
 for (m,j),(lo,hi,f) in tab.items():
  if j!=None and not b:continue
  change=j!=None and f!=x[j]
  tie=(int(change),abs(f-x[j]) if change else 0,sorted(names[i] for i in m),names[j] if change else '')
  value=(tie,[j,f] if change else [-1,0])
  edits[m]=min(edits.get(m,value),value)
 minimum=min(map(len,edits));opt=[m for m in edits if len(m)==minimum]
 def run(cost):
  return min(opt,key=lambda z:(cost(z),edits[z][0]))
 def chain(permutation):
  return min((m for m in edits if m==set(permutation[:len(m)])),key=len)
 # Hamming loss on unknown binary labels gives worst relative regret via adversarial truth assignment.
 def minimax(m):
  return max(len(m^v) for v in opt)
 a={'exact':min(opt,key=lambda z:edits[z][0]),'score':run(lambda m:sum(x[i] for i in m)),'gap':run(lambda m:-sum(inc[i] for i in m)),'regret':run(minimax),
    'lowest':chain(sorted(U,key=lambda i:(x[i],names[i]))),'violation':chain(sorted(U,key=lambda i:(-inc[i],x[i],names[i])))}
 samples=[chain(u) for u in it.permutations(range(4))]
 return opt,a,samples,edits
def risks(y,opt,a,samples):
 # Explicit complete truth table, weighted cost in quarter units. Uniform prefix uses all 24 permutations.
 patterns=list(it.product(*[([0,1] if x==-1 else [x]) for x in y]));assert all(set(v)<={0,1} for v in patterns)
 choices=list(dict.fromkeys([*opt,*a.values(),*samples]))
 values={};notes={}
 for b in [1,2,4,8,16]:
  losses={m:[sum(4*w[i] for i in m)+sum(b*(1-w[i]) for i in U-m) for w in patterns] for m in choices}
  actual=losses[a['exact']];lo=[min(l) for l in zip(*(losses[z] for z in opt))];hi=[max(l) for l in zip(*(losses[z] for z in opt))]
  if b==4:
   gap=[x-u for x,u in zip(actual,lo)];span=[x-u for x,u in zip(hi,lo)]
   signs=[{(x>y)-(x<y) for x,y in zip(losses[m],losses[v])} for m,v in it.combinations(opt,2)]
   notes=dict(gain_lo=min(gap)/16,gain_hi=max(gap)/16,span_lo=min(span)/16,span_hi=max(span)/16,certain_conflict=int(any(len(s)==1 and 0 not in s for s in signs)),ambiguous=int(any(len(s)>1 for s in signs)))
  single={k:[24*x for x in losses[v]] for k,v in a.items()}
  single['uniform24']=[sum(x) for x in zip(*(losses[m] for m in samples))]
  single['oracle']=[24*x for x in lo]
  for name,v in single.items():
   dif=[x-24*t for x,t in zip(v,actual)]
   values[b,name]=(min(v),max(v),min(dif),max(dif))
 return values,notes
def compare(row,expect):
 for k,v in expect.items():
  if isinstance(v,str):assert row[k]==v,(k,row[k],v)
  else:assert math.isclose(float(row[k]),v,abs_tol=1e-12,rel_tol=0),(k,row[k],v)
def audit(path,tag):
 start=time.perf_counter()
 files=[path/x for x in ('graphs.json','contracts.gz','decisions.gz','membership.csv','statistics.csv')]
 signatures={p.name:sha(p) for p in files}
 graphs={d:Raw(*v) for d,v in read(files[0]).items()}
 records={};groups=co.defaultdict(list);conditions=co.defaultdict(list);cases=0;lp=[];feas=0;actual=0
 decision=iter(stream(files[2]));tested=set();lp_seen=set();image_ids=set()
 for r in stream(files[1]):
  s=r['s'];q=r['q'];ax=r['axis'];g=graphs[ax];cases+=1;image_ids.add(r['key'])
  assert len(s)==g.n and len(set(q))==len(q)==4 and all(0<=x<=S and type(x)==int for x in s)
  assert all(0<=j<g.n for j in q)
  k=r['group'],ax,r['model'],r['key'];assert k not in tested;tested.add(k)
  if tag=='050':assert set(q)==set(sorted(range(g.n),key=lambda j:(-s[j],g.v[j]))[:4])
  tab=g.eliminate(s,q);inc=[g.violation(s,j) for j in q]
  feas+=len(tab)
  if k[:3] not in lp_seen or r['key']=='994117f70d3655840a59':
   g.check_lp(s,q,tab);lp_seen.add(k[:3]);lp.append([*k,len(tab)])
  for b in [0,1]:
   z=next(decision);actual+=1
   for f in ['group','axis','model','key','q','y']:assert z[f]==r[f]
   assert z['b']==b and z['inc']==inc and z['x']==[s[j] for j in q]
   opt,a,samples,edits=policies(s,q,g,inc,tab,b)
   assert z['r']==len(opt[0]) and sorted(map(pack,opt))==z['opt']
   assert {name:pack(v) for name,v in a.items()}==z['act']
   assert z['draws']==list(map(pack,samples))
   assert z['edits']=={str(pack(m)):v[1] for m,v in edits.items()}
   for key,x in r.get('ref',{}).get(str(b),{}).items():assert x==pack(a[key])
   values,notes=risks(r['y'],opt,a,samples)
   for (beta,name),v in values.items():groups[(*k[:3],b,beta,name)].append(v)
   M={j for j in U if all(j in t for t in opt)};P={j for j in U if any(j in t for t in opt)}
   row=dict(k=4,r=len(opt[0]),count=len(opt),M=pack(M),P=pack(P),K=pack(U-P),U=pack(P-M),
            intersection=len(M),union=len(P),keep=len(U-P),flex=len(P-M),same=int(a['exact']==a['score']==a['gap']==a['regret']),
            known=4-r['y'].count(-1),depth=max(g.depth[j] for j in q),multiparent=sum(g.many[j] for j in q),
            calibration={'old601':'1000fit' if k[0]=='historic' else '936fit','common':'5fold','coco':'COCO-fit'}[ax],**notes)
   assert z['multi']==row['multiparent'] and z['depth']==row['depth']
   records[(*k,b)]=row
   for dim,val in {'all':'all','axis':ax,'model':k[2],'joint':ax+'/'+k[2],**{c:row[c] for c in ['depth','known','multiparent','calibration','r']}}.items():
    conditions[k[0],b,dim,str(val)].append((k[3],row))
 assert next(decision,None) is None and actual==len(records)==2*cases
 for v in csvread(files[3]):
  row=records.pop((v['cohort'],v['axis'],v['model'],v['key'],int(v['budget'])))
  compare(v,row)
 assert not records
 num=len(conditions)
 for v in csvread(files[4]):
  data=conditions.pop((v['group'],int(v['b']),v['stratum'],v['value']))
  n=len(data);hist=co.Counter(r['count'] for _,r in data)
  assert {int(a):b for a,b in json.loads(v['hist']).items()}==hist
  expected=dict(n=n,k=4,images=len(set(k for k,r in data)),infeasible=0,unique=hist[1],multiple=n-hist[1],multi_rate=(n-hist[1])/n,maxsets=max(hist),certain_gain=sum(r['gain_lo']>0 for k,r in data),possible_gain=sum(r['gain_hi']>0 for k,r in data))
  expected.update({key:sum(r[key[4:]] for k,r in data)/n for key in v if key.startswith('avg_')})
  compare(v,expected)
 assert not conditions
 out=[]
 for (grp,ax,m,b,be,name),v in sorted(groups.items()):
  vals=[sum(c)/(16*24*len(v)) for c in zip(*v)]
  out.append(dict(group=grp,axis=ax,model=m,b=b,beta=be/4,method=name,n=len(v),loss_lo=vals[0],loss_hi=vals[1],minus_exact_lo=vals[2],minus_exact_hi=vals[3],certain_better=sum(x[3]<0 for x in v),certain_worse=sum(x[2]>0 for x in v),unknown_direction=sum(x[2]<0<x[3] for x in v)))
 with (H/(tag+'-bounds.csv')).open('w',newline='') as f:
  wr=csv.DictWriter(f,list(out[0]));wr.writeheader();wr.writerows(out)
 receipt=dict(status='PASS',contracts=cases,images=len(image_ids),budget_rows=actual,role_boxes=cases*48,valid_boxes=feas,statistics=num,policy_decisions=actual*6,uniform_permutations=actual*24,linear_program_role_checks=48*len(lp),sampled_linear_programs=lp,sha256=signatures,seconds=round(time.perf_counter()-start,3))
 print(json.dumps(receipt,indent=1))
 (H/(tag+'-receipt.json')).write_text(json.dumps(receipt,indent=1)+'\n',encoding='utf8')
if __name__=='__main__':
 arg='045' if len(sys.argv)==1 else sys.argv[1]
 p=R/('QARC-NEXT-'+arg) if arg in ['045','050'] else Path(arg)
 audit(p,p.name[-3:])
