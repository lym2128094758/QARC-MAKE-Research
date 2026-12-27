"""Recompute all summaries from masks, check optimality independently, test leaf reductions."""
from pathlib import Path
import os,sys,time,json,csv,io,itertools,math,gzip,statistics,hashlib
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
from collections import Counter,defaultdict
import numpy as np
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H))
import evaluate as V
I=V.I;P=V.P
if not __debug__:raise RuntimeError('assertions required')
def table(name,rows):
    s=io.StringIO();w=csv.DictWriter(s,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader();w.writerows(rows);(H/name).write_bytes(s.getvalue().encode('utf8'))
def upper_pair(x,arcs):
    # Propagate distances in reverse edge order, independent of SciPy distances.
    anc=[{} for _ in x]
    for a,b in arcs:
        anc[b][a]=1
        for u,h in anc[a].items():anc[b][u]=min(anc[b].get(u,10**6),h+1)
    return [(a,b,h) for b,d in enumerate(anc) for a,h in d.items()]
def constraints(x,q,paths,t):
    rank={int(v):i for i,v in enumerate(q)}
    bad=[];forced=set();pairs=[]
    for a,b,h in paths:
        residual=int(x[b])-int(x[a])-I.EPS*h-t*((a not in rank)+(b not in rank))
        if residual>0:
            e=[rank[u] for u in (a,b) if u in rank]
            assert e
            if len(e)==1:forced.add(e[0])
            else:pairs.append(tuple(e))
            bad.append([a,b,h,residual,e])
    es=[e for e in pairs if not set(e)&forced]
    return bad,forced,es
def exhaustive(es,w):
    active=sorted(set(itertools.chain.from_iterable(es)))
    if not active:return 0,1
    # Complete independent backtracking over good/bad free vertices, monotone pruning.
    hits=[sum((v in e)<<i for i,e in enumerate(es)) for v in active]
    todo=[(0,(1<<len(es))-1,0)];best=sum(w);tested=0
    while todo:
        j,rem,c=todo.pop();tested+=1
        if not rem:best=min(best,c);continue
        if c>=best or j==len(active):continue
        if not rem&hits[j]:todo.append((j+1,rem,c));continue
        todo.append((j+1,rem,c));todo.append((j+1,rem&~hits[j],c+w[active[j]]))
    return best,tested
def peel(es,w):
    if not es:return 0
    if len(es)==1:
        a,b=es[0];return 1<<(a if w[a]<=w[b] else b)
    adj=defaultdict(set);wt=list(w)
    for i,j in es:adj[i].add(j);adj[j].add(i)
    nodes=[i for i in adj if len(adj[i])==1]
    picked=0;stack=[]
    def drop(v):
        for t in adj.pop(v):
            adj[t].remove(v)
            if len(adj[t])==1:nodes.append(t)
    while nodes:
        v=nodes.pop()
        if v not in adj or len(adj[v])!=1:continue
        u=next(iter(adj[v]))
        if wt[u]<=wt[v]:picked|=1<<u;drop(u)
        else:
            wt[u]-=wt[v];stack.append((v,u));drop(v)
    residual=[(i,j) for i,j in es if i in adj and j in adj]
    picked|=V.solve(residual,wt)
    for v,u in reversed(stack):
        if not ((picked>>u)&1):picked|=1<<v
    return picked
def benchmark(records):
    results={}
    for name,fn in [('branch',V.solve),('peel',peel)]:
        for e,w,b in records:
            z=fn(e,w)
            assert V.cost(z,w)==b and all((z>>a)&1 or (z>>b)&1 for a,b in e)
    times={'branch':[],'peel':[]}
    for i in range(6):
        for name in (('branch','peel') if i%2==0 else ('peel','branch')):
            fn=V.solve if name=='branch' else peel
            start=time.perf_counter_ns()
            for e,w,b in records:fn(e,w)
            times[name].append(time.perf_counter_ns()-start)
    return dict(n=len(records),times=times,median_ns={key:statistics.median(v) for key,v in times.items()})
def main():
    begin=time.perf_counter();cells=[];strata=[];budgets=[];witnesses=[];trials=0;count=0;bench=[];nres=0
    unique=defaultdict(set);uunit=Counter();timegrid=Counter();act=Counter();hist=Counter()
    for ds,models in P['datasets'].items():
        axis,E=I.graph(ds);isparent=set(a for a,b in E);paths=upper_pair(axis,E)
        for m in models:
            f=H/(ds+'-'+m+'.npz');rec=I.read(f.with_suffix('.json'))
            assert rec['sha256']==I.sha(f)
            ids,x,ranks=V.data(ds,m)
            with np.load(f,allow_pickle=False) as z:b={k:z[k] for k in z}
            assert np.array_equal(b['q'],ranks)
            assert V.digest(x.astype('<i8'))==rec['input']['scores']
            keys=[u.decode() for u in b['keys']]
            timegrid.update(rec['timing'])
            for ik,k in enumerate(P['k']):
                q=ranks[:,:k];w=np.array([[1]*k,[1+int(j<(k+1)//2) for j in range(k)]])
                for it,t in enumerate(I.T):
                    c=ik,it;g=b['cost'][c];ok=b['feasible'][c].astype(bool);N=len(ok)
                    assert (g[~ok]==-1).all() and (g[ok]>=0).all()
                    grids=[('max_depth',b['qdepth'][c]),('multiple_parents',b['qmulti'][c]),('violating_pairs',b['pairs'][c]),('overlap_ViT',b['overlap'][c]),('mandatory',b['forced'][c])]
                    for j,weight in enumerate(P['costs']):
                        rule={'graph':ds,'model':m,'k':k,'tau':P['tau'][it],'weight':weight}
                        opt,old,release,adv=g[:,j].T
                        assert np.all(old==release) and np.all(old>=opt) and np.all(adv>=opt)
                        dif=(old>opt);err=adv>opt
                        unique[weight].update(keys[i] for i in np.flatnonzero(dif));act[weight]+=int(err.sum())
                        if weight=='unit':
                            uunit.update(keys[i] for i in np.flatnonzero(dif))
                            assert not np.any((opt<=1)&dif)
                        cells.append(dict(**rule,N=N,feasible=int(ok.sum()),infeasible=int((~ok).sum()),greedy_gap=int(dif.sum()),reduced_gap=int(err.sum()),worse_after_reduction=int((adv>old).sum()),mean_excess=float((old-opt)[ok].mean()) if ok.any() else None,max_excess=int((old-opt).max()),max_reduced_excess=int((adv-opt).max()),opt_sum=int(opt[ok].sum()),old_sum=int(old[ok].sum()),reduced_sum=int(adv[ok].sum())))
                        for budget in [0,1,2,3,4,8,16,32]:
                            budgets.append(dict(**rule,budget=budget,N=N,exact=int(((opt<=budget)&ok).sum()),baseline=int(((old<=budget)&ok).sum()),reduced=int(((adv<=budget)&ok).sum())))
                        for attr,arr in grids:
                            for v in np.unique(arr):
                                ii=arr==v;strata.append(dict(**rule,stratum=attr,value=int(v),N=int(ii.sum()),feasible=int((ii&ok).sum()),baseline_gap=int((ii&dif).sum()),reduced_gap=int((ii&err).sum())))
                    for i in np.flatnonzero(ok&(b['residual'][c]>0)):
                        i=int(i);Q=q[i].tolist();bad,forced,es=constraints(x[i],Q,paths,t)
                        assert len(es)==b['residual'][c][i] and len(forced)==b['forced'][c][i]
                        nres+=1
                        wt=[w[0].tolist(),w[1].tolist(),[1+2*(v in isparent) for v in Q]]
                        for j,W in enumerate(wt):
                            value,steps=exhaustive(es,W);trials+=steps;count+=1
                            assert value+sum(W[v] for v in forced)==g[i,j,0]
                            bench.append((es,W,value))
                        if g[i,0,1]>g[i,0,0] or np.any(g[i,:,3]>g[i,:,0]) or (g[i,2,1]>g[i,2,0] and hist[ds,m,k,it]==0):
                            witnesses.append(dict(graph=ds,model=m,k=k,tau=P['tau'][it],key=keys[i],Q=Q,
                                blockers=bad,forced=sorted(forced),weights=wt,cost=g[i].tolist(),changes=b['actual'][c][i].tolist()))
                            hist[ds,m,k,it]+=1
            print('checked',ds,m,count,'residual cases',flush=True)
    table('cells.csv',cells);table('strata.csv',strata);table('budgets.csv',budgets)
    V.put(H/'counterexamples.json',witnesses)
    # Store no raw score values. Endpoint margins suffices for cost verification.
    stats=dict(N=sum(v['N'] for v in cells)//3,finite=sum(v['feasible'] for v in cells)//3,exhaustive_trials=trials,
       exhaustive_cases=count,residual=nres,unique_baseline_missed={k:len(v) for k,v in unique.items()},unique_unit=uunit,
       reduced_missed=act,timegrid=timegrid,benchmark=benchmark(bench),source=I.sha(Path(__file__)))
    stats['elapsed']=time.perf_counter()-begin
    V.put(H/'analysis.json',stats);print(json.dumps(stats,indent=2))
if __name__=='__main__':main()
