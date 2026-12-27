"""All estimates within a single source x cohort x model x axis x budget. Never pool repeated observations."""
import sys,collections,math,time
from pathlib import Path
W=Path(__file__).resolve().parent
sys.path.insert(0,str(W.parent/'QARC-NEXT-045'))
from engine import *
from scipy.stats import binomtest
def stats(n):
 h=R/f'QARC-NEXT-{n}';obs=list(read(h/'decisions.gz'));risk=list(read(R/f'QARC-NEXT-047/{n}-risk.gz'))
 assert len(risk)==len(obs)*5
 groups=collections.defaultdict(list);rows=[];loo=[];times=time.time()
 for i,r in enumerate(obs):groups[r['group'],r['axis'],r['model'],r['b']].append(i)
 for (g,a,m,b),ix in groups.items():
  N=len(ix);assert len(set(obs[i]['key'] for i in ix))==N
  rng=np.random.default_rng(52044);bs=rng.integers(N,size=(4000,N))
  for t,c in enumerate([.25,.5,1,2,4]):
   zz=[risk[i*5+t] for i in ix]
   assert all(r['i']==i and r['c']==c for i,r in zip(ix,zz))
   for name in zz[0]['out']:
    vec=np.array([[np.nan if x is None else x for x in r['out'][name]] for r in zz])
    lo,hi=vec[:,2],vec[:,3];L,H=lo.mean(),hi.mean()
    # No assumptions across unknowns. Within each cell every image occurs once.
    boot=np.stack([lo,hi],1)[bs].mean(1)
    l,h=np.quantile(boot[:,0],.025),np.quantile(boot[:,1],.975)
    w=int((hi< -1e-12).sum());loss=int((lo>1e-12).sum());known=np.abs(hi-lo)<1e-12
    def prob(z):
     masks=z['draws'] if name=='uniform24' else z['opt'] if name=='uniform_opt' else [z['act'][name]]
     return [sum((mask>>k)&1 for mask in masks)/len(masks) for k in range(4)]
    pp=np.array([prob(obs[i]) for i in ix])
    base=np.array([[(obs[i]['act']['exact']>>j)&1 for j in range(4)] for i in ix])
    diff=np.any(pp!=base,axis=1);truth=np.array([obs[i]['y'] for i in ix])
    strict=~np.isnan(vec[:,5])
    a1=vec[strict,5].mean() if strict.any() else None;a2=vec[strict,6].mean() if strict.any() else None
    data=dict(group=g,axis=a,model=m,b=b,c=c,method=name,N=N,multiple=sum(len(obs[i]['opt'])>1 for i in ix),annotated=int((truth>=0).any(1).sum()),complete=int((truth>=0).all(1).sum()),different=int(diff.sum()),identified_differences=int((diff&known).sum()),wins=w,losses=loss,unresolved=int((~known).sum()),withdraw=pp.sum(1).mean(),coverage=1-pp.mean(),risk_lo=vec[:,0].mean(),risk_hi=vec[:,1].mean(),paired_lo=L,paired_hi=H,outer025=l,outer975=h,mean_worst_regret=vec[:,4].mean(),oracle_lo=np.mean([z['oracle'][0] for z in zz]),oracle_hi=np.mean([z['oracle'][1] for z in zz]),strict_N=int(strict.sum()),strict_lo=a1,strict_hi=a2,p_sign_descriptive=binomtest(w,w+loss).pvalue if w+loss else None,loo_lo_min=(lo.sum()-lo.max())/(N-1) if N>1 else None,loo_hi_max=(hi.sum()-hi.min())/(N-1) if N>1 else None)
    rows.append(data)
    if c==1:
     by=collections.defaultdict(set)
     for j,i in enumerate(ix):
      for k,node in enumerate(obs[i]['q']):
       if pp[j,k]!=base[j,k]:by[node].add(j)
     for node,jj in by.items():
      keep=sorted(set(range(N))-jj);loo.append(dict(group=g,axis=a,model=m,b=b,method=name,exclude_node=node,removed=len(jj),n=len(keep),lo=lo[keep].mean() if keep else None,hi=hi[keep].mean() if keep else None))
 write(W/(n+'-estimates.csv'),rows);write(W/(n+'-class.csv'),loo)
 pairs=[]
 for k,j in itertools.combinations(groups,2):
  if k[3]!=j[3]:continue
  a,b=[{obs[i]['key'] for i in groups[v]} for v in (k,j)]
  pairs.append(dict(cell1=k,cell2=j,n1=len(a),n2=len(b),common=len(a&b)))
 if pairs:write(W/(n+'-overlap.csv'),pairs)
 print(n,len(rows),time.time()-times)
 for x in rows:
  if x['b']==1 and x['c']==1 and x['method']=='score':print(*[x[j] for j in ['group','axis','model','N','multiple','different','wins','losses','paired_lo','paired_hi','outer025','outer975']])
 if n=='050':
  flow=list(csv.DictReader((R/'QARC-NEXT-050/flow.csv').open()));out=[]
  for ds,g in itertools.product(['oi','coco'],['pilot','A','B']):
   part=[x for x in flow if x['ds']==ds and x['group']==g];N=len(part)
   for k in ['D','K','take','multiple']:
    w=sum(int(x[k]) if k!='multiple' else int(x['sets'])>1 for x in part)
    ci=binomtest(w,N).proportion_ci() if N else None
    out.append(dict(ds=ds,group=g,measure=k,total=N,count=w,share=w/N if N else None,low=ci.low if ci else None,high=ci.high if ci else None))
  write(W/'rates.csv',out)
if __name__=='__main__':
 for n in sys.argv[1:] or ['045','050']:stats(n)
