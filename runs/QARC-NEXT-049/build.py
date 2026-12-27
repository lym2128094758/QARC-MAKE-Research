"""Local-only label joins. Publish sufficient statistics without private keys or image IDs."""
import os,csv,gzip,hashlib,sys,json,itertools,time,collections as C
from pathlib import Path
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import csr_matrix
H=Path(__file__).resolve().parent;R=H.parent
for n in ['018','032','033']:sys.path.insert(0,str(R/('QARC-NEXT-'+n)))
from inputs import graph,sha
from second import raw,rows,doc,csvrows
from review import P,load,subset
D=P.parent.parent/'QARC-044-055/active'
plan=doc(H/'plan.json')
def csvout(name,arr):
 with (H/name).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,list(arr[0]));w.writeheader();w.writerows(arr)
def write(p,obj):p.write_text(json.dumps(obj,indent=1,ensure_ascii=False)+'\n',encoding='utf8')
def ceildiv(a,b):return -(-a//b)
def mincover(a,req):
 # A row i is measured in integer units of 1/(4*600*4*n_i) with beta in quarter units.
 active=req>0
 if not active.any():return 0,0,0
 b=a[active];d=req[active]
 if np.array_equal(d,b.sum(1)):
  n=int(b.any(0).sum());return n,n,n
 x=milp(np.ones(a.shape[1]),integrality=1,bounds=Bounds(0,1),constraints=LinearConstraint(csr_matrix(b),d,np.inf),options={'mip_rel_gap':0.0,'time_limit':120,'presolve':True})
 assert x.success and np.all(b@np.rint(x.x)>=d) and abs(x.fun-round(x.fun))<1e-6 and abs(x.fun-x.mip_dual_bound)<1e-6,x.message
 # Recheck each row's necessary count using the largest individual reductions.
 lower=max(np.searchsorted(np.cumsum(np.sort(v)[::-1]),t)+1 for v,t in zip(b,d))
 # Reduction of total unmet width, truncating at zero; deterministic scheduling comparator.
 q=d.copy();g=0;used=np.zeros(a.shape[1],bool)
 while np.any(q>0):
  gain=np.minimum(b,q[:,None]).sum(0);gain[used]=0
  j=gain.argmax();assert gain[j]>0
  q=np.maximum(0,q-b[:,j]);used[j]=True;g+=1
 assert lower<=round(x.fun)<=g
 return int(round(x.fun)),int(lower),g
def main():
 D.mkdir(parents=True,exist_ok=True);t=time.perf_counter()
 refs=load();tasks=subset(refs);assert len(tasks)==30
 axes={d:graph('old601' if d=='old' else d)[0] for d in ('common','old','coco')}
 ids={(d,u):r['id'] for (d,m,b,u),q,r in raw()}
 def key(d,u,i):return ('coco' if d=='coco' else 'OI',ids[d,u],axes[d][i])
 ext={(r['dataset'],r['u'],int(r['q'])):int(r['label']) for r in csvrows(P/'extended.csv') if r['label']}
 assert len(ext)==88
 tokens={key(r['dataset'],r['u'],r['q']):k for k,r in tasks.items()}
 assert len(tokens)==30
 for r in refs:assert ext.get((r['dataset'],r['u'],r['q']),'')==r['direct_label']
 pub=sorted(tokens,key=lambda k:hashlib.sha256(('QARC-049-order'+tokens[k]).encode()).hexdigest())
 ind={k:i for i,k in enumerate(pub)}
 write(D/'key.json',[tokens[k] for k in pub])
 loc=R/'QARC-NEXT-034/positions.jsonl.gz'
 meth=plan['all_methods'];groups=C.defaultdict(list);all_y=C.defaultdict(set)
 for r in rows(loc):
  ds=r['g'].split('/')[0];g=r['g']
  for j,z in enumerate(r['q']):
   name=key(ds,r['u'],z)
   y=ext.get((ds,r['u'],z),r['y'][j])
   if y>=0:all_y[name].add(y)
   keeps=[]
   for m in meth:
    mret=r['ret'][m]; keeps.append(sum(a[j] for a in mret)*(600//len(mret)))
   groups[g].append((name,y,keeps,r['s'][j]))
 assert sum(map(len,groups.values()))==756*4
 assert not any(len(x)>1 for x in all_y.values())
 assert not any(k in all_y for k in pub)
 todo=sorted(set(k for gr in groups.values() for k,y,_,_ in gr if y<0))
 unknown={k:i for i,k in enumerate(todo)}
 known_elsewhere=sum(k in all_y for k in todo)
 assert not known_elsewhere
 row=[];features=C.defaultdict(list);extra=set();details=[];anons=[];stats=[]
 for g,arr in sorted(groups.items()):
  assert len(set(k for k,y,a,s in arr))==len(arr)
  for i,j in itertools.combinations(range(len(meth)),2):
   a=np.zeros(len(todo),dtype=int);pos=neg=0
   for k,y,v,s in arr:
    x=v[i]-v[j]
    if y==1:pos-=x
    elif y==0:neg+=x
    else:
     a[unknown[k]]=x
     if (i,j)==(0,1) and x:
      assert k in ind and abs(x)==600
      features[ind[k]].append((s,len(set(v)),sum(v[l]!=v[p] for l,p in itertools.combinations(range(len(v)),2))))
   row.append((g,len(arr),i,j,pos,neg,a))
   if (i,j)==(0,1):
    assert pos%600==neg%600==0
    co=[int(a[unknown[k]]//600) for k in pub]
    anons.append(dict(group=g,N=len(arr)//4,pos=pos//600,neg=neg//600,coeff=co))
   stats.append(dict(group=g,a=meth[i],b=meth[j],images=len(arr)//4,unresolved=int(np.count_nonzero(a)),in30=sum(bool(a[unknown[k]]) for k in pub),positive_constant_600=pos,negative_coefficient_600=neg,width_1=2*abs(a).sum()/(600*len(arr)),width_if30=2*(abs(a).sum()-sum(abs(a[unknown[k]]) for k in pub))/(600*len(arr))))
 csvout('comparison.csv',stats)
 assert len(features)==30
 score=[np.mean([s for s,_,_ in features[i]]) for i in range(30)]
 rank=np.argsort(np.argsort(score,kind='stable'),kind='stable')
 disagreement=[sum(z for s,n,z in features[i]) for i in range(30)]
 derived=[k for k in pub if tasks[tokens[k]]['status']=='ANCESTOR_DERIVED']
 implications=[(ind[x],ind[z]) for x,z in itertools.permutations(pub,2) if x[:2]==z[:2] and any(' > '+tasks[tokens[z]]['name'] in (' > '+s).split(' > '+tasks[tokens[x]]['name'])[0] for s in tasks[tokens[x]]['chains'])]
 # Separately count unambiguous positive food descriptions, without promoting them to class labels.
 cap={}
 capfile=D/'coco_val.jsonl'
 if capfile.exists():
  for e in map(json.loads,capfile.open('rb')):
   if 'food' in e['caption'].lower().split():cap[int(e['image_id'])]=1
 capids=[ind[k] for k in pub if k[0]=='coco' and int(k[1]) in cap and tasks[tokens[k]]['name']=='food']
 problem=dict(groups=anons,confidence_rank=rank.tolist(),disagreement=disagreement,ancestor_sensitivity=[ind[k] for k in derived],child_to_parent_sensitivity=implications,caption_food_sensitivity=capids)
 write(H/'problem.json',problem)
 # Keep full representation private. Public anonymous contributions of reviewed 30 to all ten method pairs.
 for g,n,i,j,p,q,a in row:
  for k in pub:
   v=int(a[unknown[k]])
   if v:details.append(dict(task=ind[k],group=g,first=meth[i],second=meth[j],keep_diff_600=v,width_at_cost1=abs(v)*2/(600*n),slope_at_cost1=-2*v/(600*n)))
 csvout('influences.csv',details)
 targets=[('exact_violation',[(0,1)]),('historical4',list(itertools.combinations(range(4),2))),('expanded5',list(itertools.combinations(range(5),2)))]
 results=[]
 for scope,pairs in targets:
  vals=[(n,a) for g,n,i,j,p,q,a in row if (i,j) in pairs]
  a=np.abs(np.array([v for n,v in vals]))
  for beta in plan['cost_beta']:
   m=4+round(beta*4)
   for tau in plan['width_tolerance']:
    limit=np.array([(round(tau*1000)*600*4*n)//(1000*m) for n,_ in vals])
    need=np.maximum(0,a.sum(1)-limit)
    count,bnd,greedy=mincover(a,need)
    results.append(dict(scope=scope,beta=beta,max_width=tau,minimum=count,max_one_row_LB=bnd,greedy=greedy,proof='support union' if tau==0 else 'integer optimum, HiGHS zero gap or trivial'))
    if scope=='exact_violation' and tau==0:assert count==30
  print(scope,results[-5:],flush=True)
 csvout('minimum.csv',results)
 audit=dict(records=756,unknown_image_concepts=len(todo),known_elsewhere=known_elsewhere,distinct_primary=len(pub),derived=len(derived),implications=len(implications),secondary_food=len(capids),wall=round(time.perf_counter()-t,3),sha256={f.name:sha(f) for f in (P/'crosswalk.json',P/'extended.csv',loc,H/'plan.json',H/'problem.json')})
 write(H/'build.json',audit); print(audit)
if __name__=='__main__':main()
