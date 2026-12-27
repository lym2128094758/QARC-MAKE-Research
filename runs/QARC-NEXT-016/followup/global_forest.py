"""One parent choice per child shared across all original positive records of a graph."""
from shared import *
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import coo_matrix
from math import prod
def graph_parts(g):
    incoming=co.defaultdict(list)
    out=co.defaultdict(list)
    for a,b in g.edges:
        incoming[b].append(a); out[a].append(b)
    options={v:sorted(values,key=g.axis.__getitem__) for v,values in sorted(incoming.items()) if len(values)>1}
    paths=[]
    def visit(p):
        for v in out[p[-1]]:
            assert v not in p
            path=p+(v,)
            paths.append(path)
            visit(path)
    for v in range(g.n):
        visit((v,))
    return options,paths

def terms(paths,options,q):
    # For each possible edit there must be a surviving blocking path not touching it at an endpoint.
    result=[]
    for v in q:
        choices={tuple((b,a) for a,b in zip(p,p[1:]) if b in options)
                 for p in paths if v not in (p[0],p[-1])}
        assert choices
        if () not in choices:
            result.append(tuple(sorted(choices)))
    return tuple(sorted(set(result)))

def factor(clauses,options):
    children=sorted({v for clause in clauses for term in clause for v,a in term})
    shape=tuple(len(options[v]) for v in children)
    result=np.zeros(shape,dtype=np.int64)
    for values in np.ndindex(shape):
        choice={v:options[v][i] for v,i in zip(children,values)}
        result[values]=int(all(any(all(choice[b]==a for b,a in term) for term in cl) for cl in clauses))
    # Drop parents which cannot affect the event for any assignment to the others.
    for i in reversed(range(len(children))):
        if np.all(np.diff(result,axis=i)==0):
            result=result.take(0,axis=i); children.pop(i)
    assert result.max()==1
    return tuple(children),result

def optimum(events,opts):
    # Max-sum bucket elimination with integer factors, deterministic ties by MID order.
    fs={}
    for _,_,_,(scope,t) in events:
        fs[scope]=fs.get(scope,0)+t
    trace=[]; peak=1
    while any(fs):
        def scope_of(v):
            return sorted(set().union(*(s for s in fs if v in s)))
        var=min({v for s in fs for v in s},key=lambda v:(prod(len(opts[b]) for b in scope_of(v)),v))
        union=scope_of(var)
        values=0
        for scope in list(fs):
            if var in scope:
                values=values+fs.pop(scope).reshape(tuple(len(opts[k]) if k in scope else 1 for k in union))
        peak=max(peak,values.size)
        axis=union.index(var)
        scope=tuple(k for k in union if k!=var)
        trace.append((var,scope,values.argmax(axis)))
        fs[scope]=fs.get(scope,0)+values.max(axis)
    answer={b:0 for b in opts}
    for b,scope,indices in reversed(trace):
        answer[b]=int(indices[tuple(answer[j] for j in scope)])
    val=int(fs.get((),0))
    assert val==sum(int(t[tuple(answer[b] for b in scope)]) for _,_,_,(scope,t) in events)
    return val,{b:opts[b][i] for b,i in answer.items()},peak

def independent_ip(events,opts):
    # Binary parent indicators and path AND variables. No tables from elimination are used.
    cost=[]; row=[]; col=[]; weight=[]; lo=[]; hi=[]
    def variable(c=0):
        cost.append(c)
        return len(cost)-1
    def constraint(pairs,left,right):
        for index,w in pairs:
            row.append(len(lo)); col.append(index); weight.append(w)
        lo.append(left); hi.append(right)
    x={(v,a):variable() for v in opts for a in opts[v]}
    for v,aa in opts.items():
        constraint([(x[v,a],1) for a in aa],1,1)
    active={}
    for cl,count in co.Counter(z[2] for z in events).items():
        y=variable(-count)
        for clause in cl:
            parts=[(y,1)]
            for term in clause:
                if term not in active:
                    z=variable()
                    active[term]=z
                    for edge in term:
                        constraint([(z,1),(x[edge],-1)],-np.inf,0)
                    constraint([(z,1)]+[(x[e],-1) for e in term],1-len(term),np.inf)
                parts.append((active[term],-1))
            constraint(parts,-np.inf,0)
    matrix=coo_matrix((weight,(row,col)),shape=(len(lo),len(cost))).tocsc()
    r=milp(cost,integrality=np.ones(len(cost)),bounds=Bounds(0,1),
           constraints=LinearConstraint(matrix,lo,hi),options={'mip_rel_gap':0.0})
    assert r.success and abs(r.mip_gap)<1e-10 and np.max(abs(r.x-r.x.round()))<1e-7
    return round(-r.fun)
def samples():
    conf=list(table(E/'confusion.csv'))
    groups=co.defaultdict(list)
    for cell,u,q,d,_,_,k,*_ in rows(E/'members.jsonl.gz'):
        ref=conf[cell]
        if ref['dataset'] in ('old601','common') and ref['source']=='010':
            groups[cell].append((u,q,d,k))
        elif ref['source']=='LONG' and ref['dataset']=='OI' and ref['model']=='siglip' and ref['recipe']=='native' and ref['query']=='fixed':
            groups[cell].append((u,q,d,k))
    assert len(groups)==69 and all(len(v)==len({a[0] for a in v})==3000 for v in groups.values())
    return conf,groups

def data(ds,conf,groups):
    active=sorted(c for c in groups if ('common' if conf[c]['dataset']=='OI' else conf[c]['dataset'])==ds)
    grids={}; maps={}
    for model in sorted({conf[c]['model'] for c in active}):
        ids,axis,edges,s,_,alt=pack(ds,model)
        maps[model]={token('OI',v):j for j,v in enumerate(ids)}
        grids[model]=s
        if alt is not None:
            grids['native']=alt
    g=Dag(axis,edges)
    assert g.edges==list(map(tuple,read(E/'edges-by-axis.json')[ds]))
    assert list(g.axis)==read(E/'axes.json')[ds]
    def inputs(c):
        model=conf[c]['model']
        grid0=grids['native' if conf[c]['source']=='LONG' else model]
        idx=[maps[model][z[0]] for z in groups[c]]
        return grid0[idx],np.array([z[1] for z in groups[c]]),int(conf[c]['tau_grid'])
    return active,g,inputs

def replay(g,s,q,t):
    # Independent from the symbolic path factors: original edges only, all singleton/edit choices.
    d=np.ones(len(q),bool); feasible=np.zeros(len(q),bool)
    for j in range(q.shape[1]):
        for start in range(0,len(q),256):
            sl=slice(start,start+256)
            d[sl]&=raw(g,s[sl],q[sl,j:j+1],t,EPS)
            feasible[sl]|=raw(g,s[sl],q[sl],t,EPS,[j])
    return d,d&~feasible

def run():
    begin=time.perf_counter()
    conf,groups=samples()
    summaries=[]; strategies=[]; assignments={}; flips=[]; factors=[]; examples=[]
    for ds in ('old601','common'):
        active,g,inputs=data(ds,conf,groups)
        opts,paths=graph_parts(g)
        left=np.array([p[0] for p in paths]); right=np.array([p[-1] for p in paths])
        toll=np.array([(len(p)-1)*EPS for p in paths])
        book={}
        for c in active:
            s,q,t=inputs(c)
            book[c]=[]
            for j,(u,query,d,k) in enumerate(groups[c]):
                if not k:
                    continue
                assert d
                width=np.full(g.n,t,dtype=np.int64)
                width[query]=0
                bad=np.flatnonzero(s[j,right]-s[j,left]>toll+width[left]+width[right])
                blockers=[paths[h] for h in bad]
                assert all({p[0],p[-1]}&set(query) for p in blockers)
                expr=terms(blockers,opts,query)
                f=factor(expr,opts)
                book[c].append((c,u,expr,f))
                factors.append([c,u,query,[[p,int(s[j,p[0]]),int(s[j,p[-1]])] for p in blockers],f[0],f[1].ravel().tolist()])
        cases=[('primary',[c for c in active if conf[c]['source']=='010'])]
        if ds=='common':
            cases.append(('plus-native',active))
        cases += [('cell-'+str(c),[c]) for c in active]
        for mode,subset in cases:
            events=[z for c in subset for z in book[c]]
            dp,chosen,peak=optimum(events,opts)
            ip=independent_ip(events,opts)
            if dp!=ip:
                fail('optimizer',dict(ds=ds,mode=mode,dp=dp,ip=ip))
            key=ds+'-'+mode
            assignments[key]=chosen
            summaries.append(dict(graph=ds,scope=mode,cells=len(subset),N=sum(len(groups[c]) for c in subset),
                K=len(events),max_preserved=dp,ip_preserved=ip,min_loss=len(events)-dp,peak_table=peak,
                parent_choices=prod(map(len,opts.values())),directed_paths=len(paths)))
            if mode.startswith('cell-'):
                continue
            for policy,selected in [('first',{v:a[0] for v,a in opts.items()}),('last',{v:a[-1] for v,a in opts.items()}),('oracle',chosen)]:
                if mode=='plus-native' and policy!='oracle':
                    continue
                trial=Dag(g.axis,[(g.axis[a],g.axis[b]) for a,b in g.edges if b not in opts or selected[b]==a])
                assert max(co.Counter(trial.child).values())==1
                retained=0
                for c in (active if policy!='oracle' else subset):
                    s,q,t=inputs(c)
                    d=np.array([bool(z[2]) for z in groups[c]]); k=np.array([bool(z[3]) for z in groups[c]])
                    nd,nk=replay(trial,s,q,t)
                    assert not (d&~nd).any() and not (d&nk&~k).any()
                    predicted={u for _,u,_,(scope,f) in book[c] if f[tuple(opts[b].index(selected[b]) for b in scope)]}
                    empirical={groups[c][j][0] for j in np.flatnonzero(k&nk)}
                    assert predicted==empirical
                    retained+=len(empirical)
                    label=policy if policy!='oracle' else 'opt-'+mode
                    strategies.append(dict(graph=ds,cell=c,model=conf[c]['model'],query=conf[c]['query'],source=conf[c]['source'],
                        k=conf[c]['actual_k'],tau=conf[c]['tau'],forest=label,N=len(s),D=int(d.sum()),K=int(k.sum()),
                        after_D=int(nd.sum()),after_K=int(nk.sum()),retained=len(empirical),lost=int((k&~nk).sum()),
                        new_D=int((nd&~d).sum()),new_K=int((nk&~d).sum())))
                    for j in np.flatnonzero((d!=nd)|(k!=nk)):
                        flips.append([c,groups[c][j][0],label,int(d[j]),int(k[j]),int(nd[j]),int(nk[j])])
                if policy=='oracle':
                    assert retained==dp
                print(ds,mode,policy,retained,'sec',round(time.perf_counter()-begin,2),flush=True)
        print(ds,'global and cell optimization complete',flush=True)
    csv_out(OUT/'optima.csv',summaries); csv_out(OUT/'forests.csv',strategies)
    dump(OUT/'parents.json',assignments)
    dump_rows(OUT/'factors.jsonl.gz',factors); dump_rows(OUT/'forest-switches.jsonl.gz',flips)
    print('factors',len(factors),'changes',len(flips),'seconds',time.perf_counter()-begin,'source',sha(Path(__file__)))
if __name__=='__main__':
    bind()
    run()
