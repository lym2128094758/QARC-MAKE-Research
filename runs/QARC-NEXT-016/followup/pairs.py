"""Short lower-bound certificates. One disjoint pair forces one lost original event."""
from global_forest import *
def matching(required,event_keys):
    # Build the conflict graph solely from the earlier single-deletion witnesses.
    by=co.defaultdict(lambda:co.defaultdict(list))
    for key in sorted(event_keys):
        for a,b in required[key]:
            by[b][a].append(key)
    ix={k:i for i,k in enumerate(sorted(event_keys))}
    edges=[]
    for b in sorted(by):
        for a,z in itertools.combinations(sorted(by[b]),2):
            for e,f in itertools.product(by[b][a],by[b][z]):
                assert e!=f
                edges.append((b,a,z,e,f))
    if not edges:
        return []
    adj=coo_matrix((np.ones(2*len(edges)),([ix[k] for e in edges for k in e[-2:]],
                 np.repeat(np.arange(len(edges)),2))),shape=(len(ix),len(edges))).tocsc()
    result=milp(-np.ones(len(edges)),integrality=np.ones(len(edges)),bounds=Bounds(0,1),
        constraints=LinearConstraint(adj,0,1),options={'mip_rel_gap':0.0})
    assert result.success and np.max(abs(result.x-result.x.round()))<1e-7
    picked=[edges[i] for i in np.flatnonzero(result.x>.5)]
    assert len({k for r in picked for k in r[-2:]})==2*len(picked)
    return picked

def direct(g,s,q,t,edge):
    # Forward topological extension on the original graph minus one edge.
    left=set(q)
    for v in q:
        low=np.maximum(0,s-t)
        high=np.minimum(SCALE,s+t)
        hold=sorted(left-{v})
        low[hold]=high[hold]=s[hold]
        low[v]=0; high[v]=SCALE
        for aa,bb in g.levels:
            for a,b in zip(aa,bb):
                if (a,b)!=edge:
                    high[b]=min(high[b],high[a]+EPS)
        if (high>=low).all():
            assert all(high[b]-high[a]<=EPS for a,b in g.edges if (a,b)!=edge)
            return int(v)
    raise ValueError('missing one-edit repair for required edge')

def main():
    start=time.perf_counter()
    required=co.defaultdict(set)
    for c,u,a,b,d,k,d1,k1,_ in rows(E/'edge-switches.jsonl.gz'):
        if k and not k1:
            assert d and d1
            required[c,u].add((a,b))
    factors={(c,u):(q,bad) for c,u,q,bad,*_ in rows(OUT/'factors.jsonl.gz')}
    conf,groups=samples()
    known=list(table(OUT/'optima.csv'))
    proof=[]; totals=[]; unique=[]
    for ds in ('old601','common'):
        active,g,inputs=data(ds,conf,groups)
        opts,_=graph_parts(g)
        bycell={c:{u:j for j,(u,*_) in enumerate(groups[c])} for c in active}
        # Retain scores only locally. Stable per-cell lookup avoids exporting full matrices.
        store={}
        def check_event(key,edge):
            c,u=key
            if c not in store:
                s,_,t=inputs(c)
                store[c]={v:(s[j].copy(),t) for v,j in bycell[c].items() if (c,v) in required}
            z,t=store[c][u]
            return direct(g,z,factors[key][0],t,edge)
        for rec in [r for r in known if r['graph']==ds]:
            mode=rec['scope']
            if mode.startswith('cell-'):
                subset=[int(mode[5:])]
            else:
                subset=[c for c in active if mode!='primary' or conf[c]['source']=='010']
            targets=[k for k in factors if k[0] in subset]
            assert len(targets)==int(rec['K'])
            picked=matching(required,targets)
            gap=int(rec['min_loss'])-len(picked)
            assert gap>=0
            totals.append(dict(graph=ds,scope=mode,loss=int(rec['min_loss']),disjoint_pairs=len(picked),gap=gap))
            for b,a,z,key1,key2 in picked:
                v1=check_event(key1,(a,b)); v2=check_event(key2,(z,b))
                proof.append([ds,mode,b,a,z,key1,key2,v1,v2])
        # Post-hoc duplication sensitivity. Same image, score map, model, query set and tau count once.
        bykey={}
        for (c,u),(q,paths) in sorted(factors.items()):
            if c not in active or conf[c]['source']!='010':
                continue
            r=conf[c]
            token0=(u,r['model'],r['recipe'],r['tau'],tuple(sorted(q)))
            clauses=terms([p for p,_,_ in paths],opts,q)
            if token0 in bykey:
                assert bykey[token0][2]==clauses
            else:
                bykey[token0]=(c,u,clauses,factor(clauses,opts))
        events=list(bykey.values())
        dp,assignment,peak=optimum(events,opts)
        assert dp==independent_ip(events,opts)
        matched=matching(required,[(c,u) for c,u,_,_ in events])
        assert len(matched)<=len(events)-dp
        for b,a,z,key1,key2 in matched:
            proof.append([ds,'dedup',b,a,z,key1,key2,check_event(key1,(a,b)),check_event(key2,(z,b))])
        totals.append(dict(graph=ds,scope='dedup',loss=len(events)-dp,disjoint_pairs=len(matched),gap=len(events)-dp-len(matched)))
        unique.append(dict(graph=ds,n=len(events),max_retained=dp,loss=len(events)-dp,
                           keys=[[c,u] for c,u,_,_ in events],chosen=assignment))
        print(ds,[z for z in totals if z['graph']==ds and not z['scope'].startswith('cell')],len(events),flush=True)
    csv_out(OUT/'pair-bounds.csv',totals)
    dump_rows(OUT/'pair-witnesses.jsonl.gz',proof)
    dump_rows(OUT/'dedup.jsonl.gz',unique)
    print('bounds with nonzero gap',[r for r in totals if r['gap']])
    print('seconds',time.perf_counter()-start,'source',sha(Path(__file__)))
if __name__=='__main__':
    bind()
    main()
