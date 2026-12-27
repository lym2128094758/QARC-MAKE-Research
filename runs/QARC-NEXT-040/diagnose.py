"""Post-hoc prefix search and certificate extraction. No changes to PLAN's estimands."""
import csv,os,sys,itertools,time,statistics,json,hashlib
from collections import Counter
from pathlib import Path
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H))
import analyze as A
from analyze import V,I,P,np
if not __debug__:raise RuntimeError('assertions required')
def policy(bad,q,x,axis):
    # Direct replay independent of evaluate.greedy: select one uncovered conflict from a dictionary.
    edges={}
    for _,_,_,gap,e in bad:
        e=tuple(q[i] for i in e);edges[e]=max(edges.get(e,0),gap)
    chosen=[];trace=[]
    while edges:
        e=min(edges,key=lambda key:(-edges[key],tuple(axis[v] for v in key)))
        d=Counter(itertools.chain.from_iterable(edges))
        i=min(e,key=lambda u:(-d[u],int(x[u]),axis[u]))
        chosen.append(i)
        trace.append([list(e),edges[e],{u:d[u] for u in e},i])
        edges={s:g for s,g in edges.items() if i not in s}
    return sum(1<<q.index(v) for v in chosen),trace
def raw(x,q,E,t):
    # Downstream lower-envelope propagation for every edit subset, including infeasible rows.
    assert len(q)<=8
    z=np.arange(1<<len(q));free=(z[:,None]&(1<<np.arange(len(q))))!=0
    l=np.tile(np.maximum(0,x-t),(len(z),1));h=np.tile(np.minimum(x+t,I.S),(len(z),1))
    l[:,q]=np.where(free,0,x[q]);h[:,q]=np.where(free,I.S,x[q])
    for u,v in reversed(E):np.maximum(l[:,u],l[:,v]-I.EPS,out=l[:,u])
    good=z[(l<=h).all(axis=1)].tolist()
    return good
def extract(ds,m,k,it,i,q,s,axis,E,key,paths,G,M):
    t=I.T[it];bad,forced,es=A.constraints(s,q,paths,t)
    old,trace=policy(bad,q,s,axis);assert old==M[0]
    wt=V.weights(q,np.bincount([a for a,u in E],minlength=len(axis))>0)
    for j,w in enumerate(wt):
        assert V.cost(old,w)==G[j][1] and V.cost(M[j+1],w)==G[j][0] and V.cost(M[j+4],w)==G[j][3]
        assert sum(w[a] for a in forced)+A.exhaustive(es,w)[0]==G[j][0]
    opts=None
    if k<=8:
        valid=raw(s,q,E,t)
        assert min(map(int.bit_count,valid))==G[0][0] and old in valid
        opts=[v for v in valid if v.bit_count()==G[0][0]]
    return dict(graph=ds,model=m,k=k,tau=P['tau'][it],key=key,Q=q,blockers=bad,forced=sorted(forced),post_forced_pairs=es,
        weights=wt,cost=G,changes=M,greedy_trace=trace,all_unit_min_masks_le8=opts)
def extra(ds,m,keys,x,seq,axis,E):
    out=[];examples=[];dep,mu,br,a,b,d=V.diag(axis,E)
    for k in (3,5,6,7):
        q=seq[:,:k];n=len(q);mp=np.full(x.shape,-1,np.int16);mp[np.arange(n)[:,None],q]=np.arange(k)
        for it,t in enumerate(I.T):
            feasible=0;errors=0
            for start in range(0,n,256):
                L=slice(start,start+256);l=mp[L][:,a];r=mp[L][:,b]
                gap=x[L][:,b]-x[L][:,a]-d-t*((l<0).astype(np.int64)+(r<0))
                bad=[[] for _ in range(len(l))]
                for j,h in zip(*np.where(gap>0)):bad[j].append([int(a[h]),int(b[h]),int(d[h]//I.EPS),int(gap[j,h]),[int(e) for e in [l[j,h],r[j,h]] if e>=0]])
                for j,v in enumerate(bad):
                    if any(not e[-1] for e in v):continue
                    feasible+=1
                    if not v:continue
                    i=j+start;Q=q[i].tolist()
                    greedy,trace=policy(v,Q,x[i],axis)
                    M={sum(1<<u for u in z[-1]) for z in v}
                    masks=sorted(range(1<<k),key=int.bit_count)
                    optimum=next(c for c in masks if all(h&c for h in M))
                    if greedy.bit_count()>optimum.bit_count():
                        errors+=1
                        valid=raw(x[i],Q,E,t)
                        assert min(map(int.bit_count,valid))==optimum.bit_count() and greedy in valid
                        examples.append([ds,m,k,P['tau'][it],keys[i],Q,greedy,optimum,trace])
            out.append(dict(graph=ds,model=m,k=k,tau=P['tau'][it],N=n,finite=feasible,baseline_miss=errors))
    return out,examples
def shrink(x,q,t,E,paths,axis):
    cases=[]
    for k in range(1,len(q)+1):
        for Q in itertools.combinations(q,k):
            Q=list(Q)
            # No need to inspect subsets rejected by the uneditable background.
            if any(int(x[b])-int(x[a])>2*t+h*I.EPS and a not in Q and b not in Q for a,b,h in paths):continue
            bad,forced,es=A.constraints(x,Q,paths,t)
            old,_=policy(bad,Q,x,axis)
            best=min((n for n in range(1<<k) if all(n&sum(1<<i for i in r[-1]) for r in bad)),key=int.bit_count)
            if old.bit_count()>best.bit_count():
                good=raw(x,Q,E,t);assert best in good and old in good and min(map(int.bit_count,good))==best.bit_count()
                cases.append([Q,old,best])
    return cases
def ablate():
    # Full independent reconstruction, preserving row multiplicity; no benchmark based on selected successes.
    base=[];hist=Counter();counter=[];ext=[];fail=[];sub=[];timing={}
    prior=I.read(H/'counterexamples.json')
    for ds,models in P['datasets'].items():
        axis,E=I.graph(ds);paths=A.upper_pair(axis,E)
        isparent=set(a for a,b in E)
        for m in models:
            f=H/(ds+'-'+m+'.npz')
            with np.load(f) as z:r={k:z[k] for k in z}
            ids,x,seq=V.data(ds,m);keys=[e.decode() for e in r['keys']]
            rows,examples=extra(ds,m,keys,x,seq,axis,E);ext.extend(rows);fail.extend(examples)
            for ik,k in enumerate(P['k']):
                for it,t in enumerate(I.T):
                    g=r['cost'][ik,it]
                    take=(g[:,0,1]>g[:,0,0])|(g[:,1,1]>g[:,1,0])|(g[:,:,3]>g[:,:,0]).any(axis=1)
                    for j in np.flatnonzero(take):
                        i=int(j);Q=seq[i,:k].tolist()
                        rec=extract(ds,m,k,it,i,Q,x[i],axis,E,keys[i],paths,g[i].tolist(),r['actual'][ik,it,i].tolist())
                        counter.append(rec)
                        if k<=8 and g[i,0,1]>g[i,0,0]:sub.append([ds,m,k,P['tau'][it],keys[i],shrink(x[i],Q,t,E,paths,axis)])
                    for j in np.flatnonzero(r['residual'][ik,it]):
                        i=int(j);Q=seq[i,:k].tolist()
                        _,forced,es=A.constraints(x[i],Q,paths,t)
                        wt=[[1]*k,[1+int(v<(k+1)//2) for v in range(k)],[1+2*(v in isparent) for v in Q]]
                        hist[len(es)]+=1
                        for a,W in enumerate(wt):
                            base.append((es,W,int(g[i,a,0])-sum(W[v] for v in forced)))
            print(ds,m,'extra prefix cells',len(ext),'counterexamples',len(counter),flush=True)
    A.table('prefix.csv',ext)
    def edge_only(e,w):
        if len(e)==1:
            u,v=e[0];return 1<<(u if w[u]<=w[v] else v)
        return V.solve(e,w)
    for group,inputs in [('all',base),('multi',[r for r in base if len(r[0])>1])]:
        rules=[('branch',V.solve),('edge_only',edge_only),('peel',A.peel)]
        times={n:[] for n,fn in rules}
        for n,fn in rules:
            for e,w,b in inputs:
                z=fn(e,w)
                assert V.cost(z,w)==b and all(z&((1<<u)|(1<<v)) for u,v in e)
        for order in itertools.permutations(rules):
            for n,fn in order:
                t0=time.perf_counter_ns()
                for e,w,b in inputs:fn(e,w)
                times[n].append(time.perf_counter_ns()-t0)
        timing[group]=dict(n=len(inputs),times_ns=times,median_ns={k:statistics.median(v) for k,v in times.items()})
    unit=lambda a:sum(z['cost'][0][1]>z['cost'][0][0] for z in a)
    out=dict(method='post hoc, not independent',prior_unit_count=unit(prior),full_unit_count=unit(counter),detail=counter,
        prefix_gaps=fail,all_subsets_of_original_k8_misses=sub,edge_hist=hist,timing=timing)
    assert unit(counter)==sum(int(r['greedy_gap']) for r in csv.DictReader((H/'cells.csv').open()) if r['weight']=='unit')
    V.put(H/'diagnostic.json',out)
    print('unit counterexamples initially/now',unit(prior),unit(counter),'extra misses',len(fail),'prefix count',sum(r['N'] for r in ext),'k8 subset errors',[(r[0],len(r[-1]),min(len(z[0]) for z in r[-1])) for r in sub],'edge hist',hist,'timing',timing)
if __name__=='__main__':ablate()
