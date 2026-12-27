"""Adversarial replay of tied relaxed MILP optima and exchange of lower-envelope witnesses."""
from study import *
def close(p,tag,score,orig,ban):
    E0=p['edges'];m=len(E0);n=len(score);inc=defaultdict(list)
    for j,(a,b) in enumerate(E0):inc[b].append(j)
    cuts=[(i,B) for _,i,v,B,z in lines(E/(tag+'-cuts.jsonl.gz'))]
    def solve():
        rows=[(xs,1,1) for xs in inc.values()]+[(B+[m+i],1,np.inf) for i,B in cuts]
        if ban:rows.append((ban,0,len(ban)-1))
        iid=[(j,k) for j,(xs,a,b) in enumerate(rows) for k in xs]
        A=coo_matrix((np.ones(len(iid)),list(zip(*iid))),shape=(len(rows),n+m)).tocsc()
        lo=np.array([a for _,a,b in rows]);hi=np.array([b for _,a,b in rows])
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore',message='Unrecognized options detected.*')
            r=milp(np.r_[np.zeros(m),np.ones(n)],integrality=1,bounds=Bounds(0,1),
                constraints=LinearConstraint(A,lo,hi),options={'threads':1,'mip_rel_gap':0.,'time_limit':120,'random_seed':0})
        assert r.success and r.mip_gap==0 and np.max(np.abs(r.x-np.rint(r.x)))<1e-8
        y=np.rint(r.x).astype(int)
        assert (A@y>=lo).all() and (A@y<=hi).all()
        return np.flatnonzero(y[:m]).tolist(),np.flatnonzero(y[m:]).tolist()
    X=orig['selected'];lost=orig['claimed_loss'];history=[]
    while True:
        real=np.flatnonzero(direct(p,score,X)).tolist()
        assert set(lost)<=set(real)
        extra=[]
        for i in sorted(set(real)-set(lost)):
            _,_,q,t,_=p['records'][i];s=score[i].tolist()
            for v in q:
                z=[max(a-t,0) for a in s]
                for k in q:z[k]=s[k]
                z[v]=0
                for j in reversed(X):
                    a,b=E0[j];z[a]=max(z[a],z[b]-eps)
                if all(x<=S and (k==v or abs(x-s[k])<=(0 if k in q else t)) for k,x in enumerate(z)):
                    B=[j for j,(a,b) in enumerate(E0) if z[b]-z[a]>eps]
                    assert B and set(X).isdisjoint(B) and (i,B) not in cuts
                    cuts.append((i,B));extra.append([i,v,B,digest(z)])
                    break
            else:raise AssertionError('missing score vector')
        history.append(dict(selected=X,relaxation=lost,real=real,added=extra))
        if not extra:break
        X,lost=solve()
    assert len(real)==p['exact_loss']
    return history
def tiny():
    # Every topologically ordered DAG with up to four vertices; small integer fixtures only.
    # Unrestricted joint edit search over {0,1,2}^n; one unit on this grid means 1/2.
    from itertools import combinations
    cnt=Counter();examples={}
    for n in range(1,5):
        possible=list(combinations(range(n),2));grid=list(product(range(3),repeat=n))
        for bm in range(1<<len(possible)):
            edges=[e for i,e in enumerate(possible) if bm>>i&1]
            inc=defaultdict(list)
            for e in edges:inc[e[1]].append(e)
            forests=list(product(*inc.values()));cnt['dags']+=1
            for tol in [0,1]:
                for tau in [0,1]:
                    def legal(E):
                        return [z for z in grid if all(z[v]-z[u]<=tol for u,v in E)]
                    allz=legal(edges);sub=[legal(g) for g in forests];events=[]
                    for s in grid:
                        # all queried together; other nodes return to background on each individual check
                        cnt['inputs']+=1
                        if any(not any(all(i==v or abs(y-x)<=tau for i,(x,y) in enumerate(zip(s,z))) for z in allz) for v in range(n)):continue
                        def survives(allowed):
                            return all(sum(x!=y for x,y in zip(s,z))>=2 for z in allowed)
                        if not survives(allz):continue
                        cnt['positives']+=1
                        truth=[int(not survives(allowed)) for allowed in sub]
                        cuts=[{e for e in edges if z[e[1]]-z[e[0]]>tol} for z in grid if sum(x!=y for x,y in zip(s,z))<=1]
                        estimate=[int(any(B.isdisjoint(g) for B in cuts)) for g in forests]
                        assert truth==estimate;cnt['forest_records']+=len(forests)
                        events.append((s,truth))
                        if min(truth)<max(truth) and 'relaxation' not in examples:
                            examples['relaxation']=dict(n=n,edges=edges,tau=tau,tolerance=tol,scores=s,forests=forests,true_loss=truth,empty_relaxation=[0]*len(truth))
                    if events:
                        cost=np.array([r[1] for r in events])
                        for w in [np.ones(len(cost),int),np.arange(1,len(cost)+1)]:
                            true=min(sum(int(weight)*row[j] for weight,(_,row) in zip(w,events)) for j in range(len(forests)))
                            assert true==int((w@cost).min());cnt['batch_checks']+=1
                        for a,(s,z) in enumerate(events):
                            for t,y in events[a+1:]:
                                if not min(z) and not min(y) and min(i+j for i,j in zip(z,y))>0:
                                    if 'weights' not in examples:examples['weights']=dict(n=n,edges=edges,tau=tau,tolerance=tol,scores=[s,t],forests=forests,losses=[z,y])
    return dict(counts=dict(cnt),examples=examples)
if __name__=='__main__':
    out=H/'evidence';t=time.perf_counter()
    registry=dict(start_time=dt(),git_commit=git('rev-parse','HEAD'),experiment_id='B-cut-counterexample',
        run_id=sha(H/'tighten.py')[:12],method='MILP and lower witness separation',dataset='old OI / discrete logic fixtures (separate)',
        split='original positive conditions; logical enumeration',seed=0,configuration='PLAN.json and method source',
        model_checkpoint='fixed, as study.py',dataset_version='same as graph-specific registry',metric_definition='actual and relaxed loss',
        hardware='Ryzen 9 7845HX CPU',environment=dict(python=platform.python_version(),scipy=scipy.__version__,numpy=np.__version__),
        output_path='evidence/tightened.json + evidence/fixtures.json',failure_reason='',dataset_hash={},sample_count={})
    traces={}
    for tag in ['cell25','common','old601']:
        src=next(out.glob(tag+'-*'))
        p,groups,s,hashes=inputs(tag)
        registry['dataset_hash'][tag]=p['event_sha'];registry['sample_count'][tag]=len(s)
        base=p['rounds'][p['winner']]['selected']
        traces[tag]=[]
        for r in read(src/'milp.json'):
            trace=close(p,tag,s,r,base if r['excluded_reference'] else None)
            traces[tag].append(trace)
            print(tag,r['excluded_reference'],[(len(z['relaxation']),len(z['real'])) for z in trace],flush=True)
    save(out/'tightened.json',traces)
    fixtures=tiny();save(out/'fixtures.json',fixtures);print(fixtures,flush=True)
    registry.update(end_time=dt(),runtime=time.perf_counter()-t,exit_status='PASS')
    save(out/'supplement.json',registry)
