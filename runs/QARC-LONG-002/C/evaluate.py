"""Audit real held-out glosses on original arcs; cross-check by endpoint inequalities."""
from train import *
import gzip,itertools,math
from scipy.special import expit
G=read(H/'graph.json')
E=list(map(tuple,G['edges']));n=len(G['axis'])
S=25*2**40;eps=S//10;taus=[S//5,3*S//20,3*S//10]
inc=co.defaultdict(list);paths=[];shortest={}
for a,b in E:inc[b].append(a)
multi={b for b in inc if len(inc[b])>1}
def parentpaths(path):
    v=path[0]
    for u in inc.get(v,[]):
        p=(u,)+path
        paths.append(p);shortest[u,p[-1]]=min(len(p)-1,shortest.get((u,p[-1]),n))
        parentpaths(p)
for i in range(n):parentpaths((i,))
assert len(shortest)==G['graph']['reachable']
left,right=np.array(list(shortest)).T;dist=eps*np.array(list(shortest.values()))
def raw(s,q,t,arcs):
    d=np.ones(len(s),bool);joint=np.zeros(len(s),bool)
    I=np.arange(len(s))
    for one in (False,True):
        for v in q.T:
            lo=np.maximum(s-t,0);hi=np.minimum(s+t,S)
            if one:lo[I[:,None],q]=hi[I[:,None],q]=s[I[:,None],q]
            lo[I,v]=0;hi[I,v]=S
            for a,b in reversed(arcs):lo[:,a]=np.maximum(lo[:,a],lo[:,b]-eps)
            ok=np.all(lo<=hi,axis=1)
            if one:joint|=ok
            else:d&=ok
    return d,d&~joint
def endpoint(s,q,t):
    batch=[]
    for first in range(0,len(s),48):
        z=s[first:first+48];v=q[first:first+48]
        cost=z[:,right]-z[:,left]-dist
        d=cost.max(axis=1)<=2*t
        radius=np.full_like(z,t);radius[np.arange(len(z))[:,None],v]=0
        bad=cost>radius[:,left]+radius[:,right]
        ref=np.zeros(len(z),bool)
        for a in v.T:ref|=~(bad & (left!=a[:,None]) & (right!=a[:,None])).any(axis=1)
        batch.append(np.stack([d,d&~ref],axis=1))
    return np.concatenate(batch)
def survives(conf):
    return bool(conf) and not set.intersection(*(set(x[1]) for x in conf))
def describe(s,q,t):
    Q=set(q);C=[]
    for p in paths:
        a,b=p[0],p[-1];gap=int(s[b]-s[a])-eps*(len(p)-1)-t*((a not in Q)+(b not in Q))
        if gap>0:C.append((p,sorted(Q&{a,b}),gap))
    assert C and all(v for _,v,_ in C) and survives(C)
    branches={b for p,_,_ in C for b in p[1:] if b in multi}
    needed=[]
    for u,v in sorted({(a,b) for p,_,_ in C for a,b in zip(p,p[1:]) if b in multi}):
        keep=[row for row in C if (u,v) not in zip(row[0],row[0][1:])]
        if not survives(keep):
            needed.append((u,v))
            assert not raw(s[None],np.array([q]),t,[e for e in E if e!=(u,v)])[1][0]
    return C,sorted(branches),needed
def enum(C):
    # Only chosen edges entering multiply-parented vertices affect a path.
    uses=[[(b,a) for a,b in zip(p,p[1:]) if b in multi] for p,v,m in C]
    active=sorted({b for U in uses for b,a in U})
    total=math.prod(len(inc[b]) for b in active)
    if total>10**6:raise RuntimeError('per-event enumeration limit')
    table=[]
    for vals in itertools.product(*(inc[b] for b in active)):
        d=dict(zip(active,vals));table.append(int(survives([v for v,U in zip(C,uses) if all(d[b]==a for b,a in U)])))
    if len(set(table))==1:return [],[table[0]]
    return active,table
def opts(factors):
    blocks=[];base=sum(1-table[0] for active,table in factors if not active)
    sol={v:sorted(inc[v])[0] for v in sorted(multi)}
    for i,(active,table) in enumerate(factors):
        if not active:continue
        group=set(active);idx=[i]
        for block in blocks.copy():
            if block[0]&group:
                group.update(block[0]);idx.extend(block[1]);blocks.remove(block)
        blocks.append((group,idx))
    low=high=base;attempts=0;unresolved=0
    for group,idx in blocks:
        keys=sorted(group);count=math.prod(len(inc[k]) for k in keys)
        def loss(d):
            fail=0
            for i in idx:
                active,table=factors[i];code=0
                for v in active:code=code*len(inc[v])+inc[v].index(d[v])
                fail+=1-table[code]
            return fail
        if count>1000000:
            high+=loss(sol);unresolved+=1;continue
        best,winner=min((loss(dict(zip(keys,choice))),choice) for choice in itertools.product(*(inc[v] for v in keys)))
        sol.update(zip(keys,winner));low+=best;high+=best;attempts+=count
    return dict(events=len(factors),individually_lost=base,lower=low,upper=high,choices=sol,assignments_tested=attempts,unresolved=unresolved)
def replay(rows,out):
    arcs=[(a,b) for a,b in E if b not in multi or out['choices'][b]==a]
    assert len(arcs)==n-G['graph']['roots']
    lost=0
    for t in taus:
        R=[(s,q) for s,q,y in rows if y==t]
        if R:
            d,k=raw(np.stack([v[0] for v in R]),np.array([v[1] for v in R]),t,arcs)
            assert d.all()
            lost+=len(R)-int(k.sum())
    assert lost==out['upper']
def run():
    import math
    units=read(A/'gloss-local.json')[:1250];t0=time.perf_counter()
    result=[];allFactors=[];allRecords=[];samples=[];conflicts=[]
    overallEdges=set();input_hash={}
    for name in ['centroid']+['linear-'+str(seed) for seed in read(H/'PLAN.json')['seeds']]:
        receipt=read(H/(name+'.json'))
        assert sha(A/(name+'.npy'))==receipt['score_file_sha']
        scores=np.load(A/(name+'.npy'))
        mu=float(scores[:250].mean());sd=float(scores[:250].std());assert sd>0
        input_hash[name]=receipt['score_file_sha']
        for mode in ['fit','native']:
            if mode=='native':p=scores if name=='centroid' else softmax(scores,axis=1)
            else:p=expit((scores-mu)/sd)
            assert np.isfinite(p).all() and 0<=p.min()<=p.max()<=1+1e-13
            s=np.rint(p*2**40).astype(np.int64)*25
            q=np.argsort(-s,axis=1,kind='stable')[:,:4]
            for t in taus:
                start=now();t1=time.perf_counter()
                check=[]
                for a,b in [(0,250),(250,282),(282,1250)]:
                    d,k=raw(s[a:b],q[a:b],t,E)
                    actual=np.stack([d,k],axis=1)
                    assert np.array_equal(actual,endpoint(s[a:b],q[a:b],t))
                    if a:check.extend(actual.tolist())
                Cid=len(result);factors=[];rows=[];incident=set();Kmulti=Kcritical=Qmulti=Qobserved=0;cover=set()
                for j,(d,k) in enumerate(check,250):
                    key,_,tags=units[j];Q=q[j].tolist()
                    incident.update(Q);Qmulti+=int(bool(set(Q)&multi));Qobserved+=len(set(Q)&set(tags))
                    samples.append([Cid,key,Q,int(d),int(k)])
                    if k:
                        C,active,needed=describe(s[j],Q,t)
                        cover.update((a,b) for path,_,_ in C for a,b in zip(path,path[1:]))
                        facts=enum(C);factors.append(facts);rows.append((s[j].copy(),Q,t))
                        Kmulti+=int(bool(active));Kcritical+=int(bool(needed))
                        conflicts.append([Cid,key,C,needed,facts])
                opt=opts(factors);replay(rows,opt)
                allFactors.extend(factors);allRecords.extend(rows)
                touched={e for e in E if set(e)&incident};overallEdges.update(touched)
                row=dict(cell=Cid,model=name,mode=mode,tau=t/S,N=len(check),D=sum(d for d,k in check),K=sum(k for d,k in check),Qmulti=Qmulti,query_labels=len(incident),query_incident_edges=len(touched),conflict_edges=len(cover),Kmulti=Kmulti,Kcritical=Kcritical,observed_top4=Qobserved,mu=mu,sd=sd,score_sha=fp(s.astype('<i8')),query_sha=fp(q.astype('<i8')),forest=opt,start_time=start,end_time=now(),runtime=time.perf_counter()-t1)
                result.append(row)
                print(Cid,name,mode,t/S,row['D'],row['K'],Qmulti,Kmulti,Kcritical,opt['lower'],opt['upper'],flush=True)
    proof=opts(allFactors);replay(allRecords,proof)
    dest=A if (H/'audit.json').exists() else H
    for name,items in [('samples',samples),('paths',conflicts)]:
        with gzip.GzipFile(str(dest/(name+'.jsonl.gz')),'wb',mtime=0) as f:
            for r in items:f.write((json.dumps(r,separators=(',',':'))+'\n').encode())
    info=meta('audit');info.update(start_time=result[0]['start_time'],end_time=now(),runtime=time.perf_counter()-t0,exit_status='passed',model_checkpoint=input_hash,configuration=sha(H/'PLAN.json'),method='reverse raw boxes and forward endpoint constraints',metric_definition='D, K, multi-parent engagement and forest losses on four distinct labels',seed=read(H/'PLAN.json')['seeds'],output_path='audit.json')
    save(dest/'audit.json',dict(meta=info,results=result,shared=proof,incident=len(overallEdges),paths=len(paths),all_unique_queries=len({(k,tuple(sorted(q))) for c,k,q,d,y in samples}),positive_units=len({k for c,k,q,d,y in samples if y})))
    if dest==A:
        for f in ['samples.jsonl.gz','paths.jsonl.gz']:assert sha(A/f)==sha(H/f)
        assert read(A/'audit.json')['shared']==read(H/'audit.json')['shared']
    print('all',proof['events'],proof['lower'],proof['upper'],len(overallEdges),flush=True)
if __name__=='__main__':
    import math
    run()
