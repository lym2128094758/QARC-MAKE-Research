"""Exact finite-domain master and raw edge separation. Inputs never include a target objective."""
from inputs import *
def blocks(cuts,edges):
    clusters=[]
    for i,parts in cuts.items():
        vs={edges[e][1] for B in parts for e in B}
        ix={i}
        for old in clusters.copy():
            if vs&old[0]:
                vs.update(old[0]);ix.update(old[1]);clusters.remove(old)
        clusters.append((vs,ix))
    return clusters
def master(n,edges,inc,cuts):
    # Eliminate y_i analytically: 1 iff all of i's disjunctions are true.
    selected={b:options[0] for b,options in inc.items()}
    loss=set();report=[]
    for vs,ix in blocks(cuts,edges):
        keys=sorted(vs)
        best=None; count=0
        for choice in itertools.product(*(inc[v] for v in keys)):
            x=set(choice)
            fail={i for i in ix if any(x.isdisjoint(B) for B in cuts[i])}
            count+=1
            if best is None or len(fail)<len(best):
                best=fail;sol=choice
        selected.update(zip(keys,sol))
        loss.update(best)
        report.append([keys,len(ix),count,len(best)])
    return sorted(selected.values()),loss,report
def propagate(s,q,t,v,edges,selected):
    lo=np.maximum(s-t,0);z=np.minimum(s+t,S)
    lo[q]=z[q]=s[q];lo[v]=0;z[v]=S
    for k in selected:
        a,b=edges[k]
        z[b]=min(z[b],z[a]+EPS)
    return z if (z>=lo).all() else None
def separate(rec,edges,chosen):
    _,_,q,t,s=rec
    for v in q:
        z=propagate(s,q,t,v,edges,chosen)
        if z is None:continue
        # Restore feasible omitted edges to strengthen the witness, always keeping the forest.
        keep=set(chosen)
        for e in range(len(edges)):
            if e in keep:continue
            a,b=edges[e]
            if z[b]-z[a]>EPS:
                trial=propagate(s,q,t,v,edges,sorted(keep|{e}))
                if trial is None:continue
                z=trial
            keep.add(e)
        B=[k for k,(a,b) in enumerate(edges) if z[b]-z[a]>EPS]
        assert B and set(B)==set(range(len(edges)))-keep and set(B).isdisjoint(chosen)
        assert (0<=z).all() and (z<=S).all() and sum(z[j]!=s[j] for j in q)<=1
        gap=np.abs(z-s);gap[q]=0
        assert gap.max()<=t
        return v,B,z
    raise ValueError('inconsistent separation')
def solve(tag,ds,events,audit):
    begin=time.perf_counter()
    axis,edges=graph(ds)
    inc=defaultdict(list)
    for e,(a,b) in enumerate(edges):inc[b].append(e)
    n=len(events);cuts=defaultdict(list);trace=[];proof=[];best=n+1
    while True:
        chosen,fail,report=master(n,edges,inc,cuts)
        lost=set()
        for k in sorted({len(r[2]) for r in events}):
            for t in T:
                ids=[i for i,r in enumerate(events) if len(r[2])==k and r[3]==t]
                for j in range(0,len(ids),256):
                    part=ids[j:j+256]
                    x=np.stack([events[i][4] for i in part])
                    q=np.array([events[i][2] for i in part])
                    ok=replay(x,q,t,[edges[e] for e in chosen],True)
                    lost.update(i for i,y in zip(part,ok) if y)
        assert fail<=lost
        if best>len(lost):best=len(lost);winner=len(trace)
        assert len(fail)<=best
        bad=sorted(lost-fail)
        rec=dict(step=len(trace),status='integer_exhaustive',U=n-len(fail),R=n-len(lost),lower=len(fail),upper=best,
                 selected=chosen,y_zero=sorted(fail),lost=sorted(lost),blocks=report,added=len(bad))
        for i in bad:
            v,B,z=separate(events[i],edges,chosen)
            cuts[i].append(tuple(B))
            proof.append([len(trace),i,v,B,z.tolist()])
        trace.append(rec)
        print(tag,rec['step'],'U',rec['U'],'R',rec['R'],'bounds',len(fail),best,'cuts',len(bad),'block peak',max((r[2] for r in report),default=1),flush=True)
        if len(fail)==best:break
        assert bad
    keys=[[c,u,q,t,sha256(s.astype('<i8').tobytes()).hexdigest()] for c,u,q,t,s in events]
    gz(tag+'-cuts.jsonl.gz',proof)
    save(tag+'.json',dict(scope=tag,graph=ds,axis=axis,edges=edges,S=S,epsilon=EPS,records=keys,
        event_sha=fp(keys),audit=audit,rounds=trace,winner=winner,exact_loss=best,cut_count=len(proof)))
    print(tag,'verified raw keys',len(keys),fp(keys),'seconds',round(time.perf_counter()-begin,3),flush=True)
if __name__=='__main__':
    start=time.perf_counter()
    for tag,ds,subset in [('cell25','common',{25}),('common','common',None),('old601','old601',None)]:
        if len(sys.argv)>1 and tag not in sys.argv[1:]:continue
        evs,audit=rebuild(ds,subset)
        print(tag,'cells',len(audit),'replayed',sum(r['N'] for r in audit),'positive',len(evs),flush=True)
        solve(tag,ds,evs,audit)
    print('total seconds',round(time.perf_counter()-start,3))
