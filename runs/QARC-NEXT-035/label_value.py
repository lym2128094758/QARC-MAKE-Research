"""Finite population certificates. Simulated labels are never applied to source data."""
import csv,numpy as np,itertools,json,time,collections,gzip,sys
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parent
sys.path.insert(0,str(R/'QARC-NEXT-034'))
from actions import rows,write,P,graph,csvrows
def classify(lo,hi):return np.where(lo>0,1,np.where(hi<0,-1,np.where((lo==0)&(hi==0),0,2)))
def run():
 start=time.time();groups=collections.defaultdict(list);out=[];traces=[];sem=[];prior=[]
 for r in rows(R/'QARC-NEXT-034/positions.jsonl.gz'):groups[r['g']].append(r)
 ext={(v['dataset'],v['u'],int(v['q'])):int(v['label']) for v in csvrows(P/'extended.csv') if v['label']}
 for g,rr in groups.items():
  ds=g.split('/')[0];y=np.array([r['y'] for r in rr]);s=np.array([r['s'] for r in rr])
  axis,edges=graph('old601' if ds=='old' else ds)
  parent=[set() for _ in axis]
  for a,b in edges:parent[b].update({a}|parent[a])
  pats=np.array(list(itertools.product((0,1),repeat=4)))
  ok=np.all((pats[None,:,:]==y[:,None,:])|(y[:,None,:]<0),axis=2)
  for j,r in enumerate(rr):
   for u,v in itertools.permutations(range(4),2):
    if r['q'][u] in parent[r['q'][v]]:ok[j]&=pats[:,v]<=pats[:,u]
  keep={k:np.rint(np.array([np.mean(r['ret'][k],0) for r in rr])*50).astype(int) for k in ['exact','lowest','violation','random50']}
  disagree=sum(keep[k]!=keep['exact'] for k in keep)
  for m in ['violation','lowest','random50']:
   diff=keep['exact']-keep[m];known=int(((1-2*y)*(y>=0)*diff).sum())
   take=np.where((y<0)&(diff!=0));d=diff[take];n=len(d)
   lo=known-abs(d).sum();hi=known+abs(d).sum();den=200*len(rr)
   vals=diff@(1-2*pats.T);bad=int((~ok.any(1)).sum())
   a=np.where(ok,vals,999).min(1).sum();b=np.where(ok,vals,-999).max(1).sum()
   if not bad:assert lo<=a<=b<=hi
   sem.append(dict(group=g,method=m,unknown=n,lo=lo/den,hi=hi/den,contradictions=bad,semantic_lo=None if bad else a/den,semantic_hi=None if bad else b/den))
   if n==0:continue
   loc=[(ds,rr[i]['u'],rr[i]['q'][j]) for i,j in zip(*take)]
   for z,k in enumerate(loc):prior.append([g,m,*k,abs(d[z])*2/den,disagree[take][z],s[take][z]])
   for mode in ['simulation','masked_direct']:
    if mode=='simulation':sel=np.ones(n,dtype=bool)
    else:sel=np.array([k in ext for k in loc])
    if not sel.any():continue
    co=d[sel];count=len(co);limit=np.sum(abs(co));const=known if mode=='simulation' else 0
    # For the masked-direct diagnostic the target is only the contribution of re-found positions.
    for seed in range(35001,35101):
     rng=np.random.default_rng(seed);rand=rng.permutation(count)
     ytrue=rng.integers(0,2,count) if mode=='simulation' else np.array([ext[k] for k in loc if k in ext])
     actual=(1-2*ytrue)*co;fin=const+sum(actual);sign=int(np.sign(fin))
     best=np.argsort(-(abs(co)+sign*actual),kind='stable') if sign else np.argsort(-abs(co),kind='stable')
     sc=s[take][sel];dsgr=disagree[take][sel]
     methods={'random':rand,'high':np.argsort(-sc,kind='stable'),'low':np.argsort(sc,kind='stable'),'width':np.argsort(-abs(co),kind='stable'),'conflict':np.argsort(-dsgr,kind='stable'),'oracle_min':best}
     for name,order in methods.items():
      tot=const+np.r_[0,np.cumsum(actual[order])];rem=limit-np.r_[0,np.cumsum(abs(co[order]))]
      status=classify(tot-rem,tot+rem);stop=int(np.flatnonzero(status!=2)[0])
      assert status[stop]==sign
      if name=='oracle_min':
       assert stop<=min(v['needed'] for v in traces[-5:])
      j=count//2
      traces.append(dict(group=g,control=m,mode=mode,seed=seed,strategy=name,n=count,needed=stop,wrong=int(status[stop]!=sign),half_width_remaining=2*rem[j]/den,half_reverse=int(np.sign(tot[j])*sign<0),half_stopped=int(stop<=j)))
     # Adaptive: among labels with equal max width choose smallest current distance to a possible threshold via direction-neutral random ties.
     order=np.lexsort((rand,-abs(co)))
     tot=const+np.r_[0,np.cumsum(actual[order])];rem=limit-np.r_[0,np.cumsum(abs(co[order]))]
     status=classify(tot-rem,tot+rem);stop=int(np.flatnonzero(status!=2)[0])
     assert status[stop]==sign
     traces.append(dict(group=g,control=m,mode=mode,seed=seed,strategy='width_random_tie',n=count,needed=stop,wrong=int(status[stop]!=sign),half_width_remaining=2*rem[j]/den,half_reverse=int(np.sign(tot[j])*sign<0),half_stopped=int(stop<=j)))
 write(H/'semantic.csv',sem)
 with (P/'active-priority.csv').open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['group','control','axis','key','q','width','disagreement','score']);w.writerows(sorted(prior,key=lambda r:-r[5]))
 with gzip.GzipFile(str(H/'trace.jsonl.gz'),'wb',mtime=0) as f:
  for row in traces:f.write((json.dumps(row,default=lambda x:x.item())+'\n').encode())
 by=collections.defaultdict(list)
 for r in traces:by[r['mode'],r['strategy']].append(r)
 for (mode,name),v in by.items():
  out.append(dict(mode=mode,method=name,runs=len(v),mean_fraction=np.mean([z['needed']/z['n'] for z in v]),max_n=max(z['needed'] for z in v),wrong=sum(z['wrong'] for z in v),mid_reverse=np.mean([z['half_reverse'] for z in v]),mid_width=np.mean([z['half_width_remaining'] for z in v]),mean_needed=np.mean([z['needed'] for z in v])))
 write(H/'strategies.csv',out);print(len(traces),'traces',sum(v['wrong'] for v in traces),'false stops, seconds',time.time()-start)
if __name__=='__main__':run()
