"""Independent withdrawal contract replay, zero-tolerance reduction and forest certificates."""
from audit16 import *
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
sys.path.insert(0,str(H.parent/'QARC-NEXT-003'))
from diagnose import maximum_fixed
def subpos(n):
    return [p for i in range(n+1) for p in itertools.combinations(range(n),i)]
def distance_cover(g,s,q,tau,delta):
    """Fix the editable set first. Every remaining endpoint admits its background box."""
    a,b=g.path_left,g.path_right
    gap=s[b]-s[a]-g.path_gap
    best=None
    for edit in subpos(len(q)):
        if len(edit)>delta:
            break
        free={q[j] for j in edit}
        pin=set(q)-free
        active=[(int(a[j]),int(b[j]),int(gap[j])) for j in np.flatnonzero(gap>0) if a[j] not in free and b[j] not in free]
        if any(z>2*tau for u,v,z in active):
            continue
        forced={x for u,v,z in active if z>tau for x in [u,v] if x in pin}
        keep=maximum_fixed(pin-forced,{(u,v) for u,v,z in active if u in pin-forced and v in pin-forced})
        count=len(pin)-len(keep)
        if best is None or count<best:
            best=count
    return best
def withdrawal():
    pub=e(R,'008')
    archive=co.defaultdict(dict)
    for ds in ('old','coco'):
        for delta in (0,1):
            for r in rows(pub/f'{ds}-m5-delta{delta}.jsonl.gz'):
                archive[ds,'vit'][r['id'],delta]=(r['q'],r['l0'],r['policies']['exact'])
    for r in rows(V/'m5-common.raw.jsonl.gz'):
        archive['common',r['model']][r['id'],r['delta']]=(r['query'],r['l0'],r['results']['exact'])
    results=[]; summary=[]
    for (ds,m),ref in archive.items():
        if ds=='old':
            ids,axis,edges,s=old('vit')
        else:
            ids,axis,edges,data,fixed,meta=load('OI' if ds=='common' else 'COCO',m)
            if ds=='common':
                s=meta['grid']
            else:
                p=read(e(R,'007B')/'vit-fit-parameters.json')
                s=grid(expit((data['cos']-p['center'])/p['scale']))
        g=Dag(axis,edges)
        select=sorted(u for u,d in ref if d==0)
        assert len(select)*2==len(ref)
        q=np.array([ref[u,0][0] for u in select])
        s=s[[ids.index(u) for u in select]]
        candidates=[co.defaultdict(list) for _ in select]
        for rm in subpos(4):
            keep=[j for j in range(4) if j not in rm]
            for edit in [()]+[(j,) for j in range(len(keep))]:
                valid=raw(g,s,q[:,keep],TAU[1],EPS,list(edit))
                for j in np.flatnonzero(valid):
                    for delta in range(len(edit),2):
                        candidates[j][delta].append((sorted(q[j,list(rm)].tolist()),sorted(q[j,[keep[x] for x in edit]].tolist())))
        for j,u in enumerate(select):
            pair=[]
            opt=g.enum(s[j],q[j],TAU[1])[0]
            for delta in (0,1):
                query,cost,policy=ref[u,delta]
                assert q[j].tolist()==query and cost==opt
                pool=candidates[j][delta]
                w=min((len(r) for r,_ in pool),default=None)
                ne=min((len(r) for r,_ in pool if len(r)<4),default=None)
                got=distance_cover(g,s[j],query,TAU[1],delta)
                if got!=w or (w is None)!=(policy['status']!='feasible') or (w is not None and (
                    len(policy['removed'])!=w or (sorted(policy['removed']),sorted(policy['edits'])) not in pool)):
                    first_error('withdrawal',dict(dataset=ds,model=m,query=query,delta=delta,raw=w,cover=got))
                pair.append(dict(delta=delta,W=w,nonempty_W=ne,lower=max(0,cost-delta),
                                 removed=policy.get('removed'),edits=policy.get('edits'),
                                 tied_removed=[list(x) for x in sorted({tuple(r) for r,_ in pool if len(r)==w})]))
            results.append(dict(dataset=ds,model=m,u=token('COCO' if ds=='coco' else 'OI',u),q=query,L0=cost,pair=pair))
        b=[r for r in results if (r['dataset'],r['model'])==(ds,m)]
        for delta in (0,1):
            items=[r['pair'][delta] for r in b]
            w=[v['W'] for v in items if v['W'] is not None]
            summary.append(dict(dataset=ds,model=m,delta=delta,N=len(b),feasible=len(w),empty_only=w.count(4),
             infeasible=len(b)-len(w),forbid_empty_infeasible=sum(v['nonempty_W'] is None for v in items),
             lower_attained=sum(v['W']==v['lower'] for v in items),total=sum(w),mean=np.mean(w),
             different=sum(r['pair'][0]['W']!=r['pair'][1]['W'] for r in b)))
        print('M5',ds,m,len(b),flush=True)
    assert len(results)==378
    csv_out(E/'contracts.csv',summary)
    dump_rows(E/'contracts.jsonl.gz',results)
def reduction():
    """Every vertex is an anchor, all edge tolerances zero. Check primal and chain cover."""
    result=[]
    for ds in ['old601','common','coco']:
        if ds=='old601':
            ids,axis,links,s=old('siglip')
        else:
            ids,axis,links,data,fixed,meta=load('OI' if ds=='common' else 'COCO','vit')
            s=meta['grid'] if ds=='common' else grid((data['cos']+1)/2)
        g=Dag(axis,links)
        for i,row in enumerate(s):
            a,b=g.path_left,g.path_right
            mask=row[b]>row[a]
            adj=csr_matrix((np.ones(mask.sum(),np.int8),(a[mask],b[mask])),shape=(g.n,g.n))
            chains=maximum_bipartite_matching(adj,perm_type='column')
            lower=int((chains!=-1).sum())
            stable=list(maximum_fixed(range(g.n),set(zip(a[mask].tolist(),b[mask].tolist()))))
            # Increasing isotonic orientation on -s. Retain stable vertices and extend.
            z=np.full(g.n,-SCALE,np.int64)
            z[stable]=-row[stable]
            for u,v in g.levels:
                np.maximum.at(z,v,z[u])
            assert np.all(z[g.child]>=z[g.parent]) and np.all(z[stable]==-row[stable])
            assert lower==g.n-len(stable)==np.count_nonzero(z!=-row)
            result.append([ds,token('COCO' if ds=='coco' else 'OI',ids[i]),lower,int(mask.sum())])
        print('zero bound',ds,len(s),flush=True)
    dump_rows(E/'reduction.jsonl.gz',result)
def forest():
    # For each possible single released anchor, pick a still-blocking path.
    # Require identical choices of parent at every child used by two witnesses.
    summary=co.Counter()
    def search(need,paths,parents,chosen):
        if not need:
            return chosen
        x=min(need)
        for p in paths:
            if x in (p[0],p[-1]):
                continue
            edges=dict(zip(p[1:],p[:-1]))
            if any(parents.get(v,u)!=u for v,u in edges.items()):
                continue
            out=search(need&{p[0],p[-1]},paths,parents|edges,chosen+[p])
            if out is not None:
                return out
        return None
    def stream():
        for cell,u,touch,loss,both,q,paths in rows(E/'positive-paths.jsonl.gz'):
            chosen=search(set(q),paths,{},[])
            summary['events']+=1
            summary['forest_witness' if chosen else 'unresolved']+=1
            summary['with_single_deletion_loss']+=loss
            yield [cell,u,chosen]
    dump_rows(E/'forest.jsonl.gz',stream())
    dump(E/'forest.json',summary)
    print('forest',dict(summary))
if __name__=='__main__':
    start=time.perf_counter()
    check()
    forest()
    withdrawal()
    reduction()
    print('seconds',time.perf_counter()-start,'script',sha(Path(__file__)))
