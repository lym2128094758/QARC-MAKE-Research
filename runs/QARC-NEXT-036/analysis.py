"""Independent interval-closure and raw-edge replay, including PANNs.
Public mode uses anonymous logits and hashes. --assets rebuilds them from private caches.
"""
import argparse, csv, gzip, hashlib, itertools, json, math, time
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.special import expit

OUT=Path(__file__).resolve().parent
RUNS=OUT.parent
S=25*(1<<40)
EPS=S//10
TAU=[.15,.2,.3]
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def publish(out,data):
    out.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=1)+'\n',encoding='utf8')
def csvout(out,rows):
    with out.open('w',encoding='utf8',newline='') as f:
        wr=csv.DictWriter(f,list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
def build(a):
    f=a/'QARC-NEXT-010'
    m=f/'audio-admitted-local.json'
    assert digest(m)==json.loads((RUNS/'QARC-NEXT-010/audio-freeze.json').read_bytes())['admitted_manifest_sha256']
    doc=json.loads(m.read_bytes())
    idx=a/'QARC-NEXT-004/external/classindex'
    assert digest(idx)=='cdd1049833c4b86127c2773ac0d14a2754b6a6d0d1798002ed5c66e699708429'
    table={r['mid']:r['display_name'] for r in csv.DictReader(idx.open(encoding='utf8'))}
    axis=doc['mids']
    names=[table[m] for m in axis]
    assert axis==sorted(axis)
    cols=[doc['ast_output_indices'][m] for m in axis]
    blocks=[]
    file=RUNS/'QARC-NEXT-010/evidence/audio-score-summary.json'
    allrec=json.loads(file.read_bytes())['batch_receipts']
    for split in ('fit','eval'):
        batches=[r for r in allrec if r['role']==split]
        ids=[]
        for j,r in enumerate(batches):
            path=f/'audio-scored'/f'{split}-{2*j:04}.npz'
            assert digest(path)==r['sha256']
            with np.load(path) as obj:
                assert obj['ids'].tolist()==r['ids']
                blocks.append(obj['scores'][:,cols])
                ids+=r['ids']
        assert ids==[r['id'] for r in doc[split]]
    units=[hashlib.sha256(('QARC-LONG-001:FSD:'+r['id']).encode()).hexdigest()[:20] for r in doc['eval']]
    pn=a/'QARC-032-042/audio/panns.npy'
    assert digest(pn) in (OUT/'panns.log').read_text(encoding='utf8').splitlines()[-1]
    panns=np.load(pn)[:,cols]
    ast=np.vstack(blocks)
    assert ast.shape==panns.shape==(319,36)
    assert np.isfinite(ast).all() and np.isfinite(panns).all()
    np.savez_compressed(OUT/'logits.npz',AST=ast,PANNs=panns)
    publish(OUT/'axis.json',dict(eval_keys=units,mids=axis,names=names,cols=cols,edges=doc['edges'],fit_count=100,
             manifest_sha256=digest(m),ast_receipts_sha256=digest(file),index_sha256=digest(idx),panns_sha256=digest(pn)))
def paths(edges):
    # graphs here are forests, preserving the original edge chain on every pair
    parent={b:a for a,b in edges}
    assert len(parent)==len(edges)
    out=[]
    for v in sorted(parent):
        z=[v]
        while z[0] in parent:
            assert parent[z[0]] not in z
            z=[parent[z[0]]]+z
            out.append(z)
    return out
def scores(x):
    return np.rint(np.ldexp(x,40)).astype(np.int64)*25
def classify(s,q,edges,tau):
    # All non-free query positions are fixed; every non-query gets its interval.
    # A released endpoint can remove only violations that touch it.
    n,m=s.shape
    ix=np.arange(n)[:,None]
    query=np.zeros_like(s,dtype=bool)
    query[ix,q]=1
    ps=paths(edges)
    if not ps:
        return np.ones(n,bool),np.zeros(n,bool),np.zeros(n,bool)
    a,b,c=np.array([(x[0],x[-1],EPS*(len(x)-1)) for x in ps],np.int64).T
    gap=s[:,b]-s[:,a]-c
    base=gap>2*tau
    joint=gap>tau*(2-query[:,a].astype(int)-query[:,b].astype(int))
    total=joint.sum(1)
    touch=np.zeros((n,m),int)
    for j,(u,v) in enumerate(zip(a,b)):
        touch[:,u]+=joint[:,j]
        touch[:,v]+=joint[:,j]
    d=~base.any(1)
    if q.shape[1]<=2:
        d=np.ones(n,bool)
        for col in q.T:
            d&=~(base&(a!=col[:,None])&(b!=col[:,None])).any(1)
    k=d&(touch[ix,q].max(1)<total)
    comp=(query[:,a]&query[:,b]).any(1)
    return d,k,comp
def direct(s,q,edges,tau,summary=False):
    # Independent evaluation of interval lower bounds along original edges.
    n,m=s.shape
    nrow=np.arange(n)[:,None]
    lo0=np.maximum(0,s-tau)
    hi0=np.minimum(S,s+tau)
    def ok(lo,hi):
        for _ in range(m+1):
            changed=False
            for a,b in edges:
                v=lo[:,b]-EPS
                if np.any(lo[:,a]<v):
                    lo[:,a]=np.maximum(lo[:,a],v)
                    changed=True
            if not changed:break
        else:raise ValueError('cycle')
        return (lo<=hi).all(1),lo
    d=np.ones(n,bool)
    for x in q.T:
        lo=lo0.copy()
        hi=hi0.copy()
        lo[np.arange(n),x]=0
        hi[np.arange(n),x]=S
        d&=ok(lo,hi)[0]
    out=[]
    for j in range(1 if summary else 0,2 if summary else q.shape[1]+1):
        for subset in itertools.combinations(range(q.shape[1]),j):
            lo=lo0.copy()
            hi=hi0.copy()
            lo[nrow,q]=hi[nrow,q]=s[nrow,q]
            free=q[:,list(subset)]
            lo[nrow,free]=0
            hi[nrow,free]=S
            passes,z=ok(lo,hi)
            out.append((subset,passes,z))
    return d,d&~np.stack([r[1] for r in out if len(r[0])<=1]).any(0),out
def counts(d,k,mask):
    n=int(mask.sum());dd=int(d[mask].sum());kk=int(k[mask].sum())
    return dict(N=n,D=dd,K=kk,K_D=kk/dd if dd else None,K_N=kk/n if n else None)
def event(i,uid,axis,names,edges,q,s,raw,tau,pn):
    ids=q[i].tolist()
    t=round(tau*S)
    d,k,out=direct(s[i:i+1],q[i:i+1],edges,t)
    assert d[0] and k[0]
    feasible=[(u,z[0]) for u,v,z in out if v[0]]
    opt=len(feasible[0][0])
    assert opt==2
    def description(j):
        return dict(mid=axis[j],name=names[j],AST_logit=raw[j],AST_native=expit(raw[j]),AST_fit=s[i,j]/S,PANNs_fit=pn[i,j]/S)
    bad=[]
    for chain in paths(edges):
        a,b=chain[0],chain[-1]
        excess=int(s[i,b]-s[i,a]-EPS*(len(chain)-1)-t*((a not in ids)+(b not in ids)))
        if excess>0:bad.append(dict(chain=[names[x] for x in chain],excess=excess/S,editable_endpoints=[names[j] for j in [a,b] if j in ids]))
    need=[]
    for e in edges:
        fewer=[x for x in edges if x!=e]
        if not direct(s[i:i+1],q[i:i+1],fewer,t,True)[1][0]:
            need.append(dict(edge=[names[x] for x in e],alternative=any((z[0],z[-1])==e for z in paths(fewer))))
    return dict(key=uid,tau=tau,query=[description(u) for u in ids],
                water_path=[description(names.index(x)) for x in ['Water','Rain','Raindrop']],
                blocking=bad,necessary=need,min_cost=opt,feasible_subsets_of_16=len(feasible),
                optimal=[dict(edits=[names[ids[j]] for j in mask],after_all_36=(z/S).tolist()) for mask,z in feasible if len(mask)==opt])
def main(a):
    tic=time.perf_counter()
    if a:build(a)
    info=json.loads((OUT/'axis.json').read_bytes())
    axis=info['mids'];names=info['names'];ids=info['eval_keys']
    edges=[(axis.index(a),axis.index(b)) for a,b in info['edges']]
    rain=[names.index(x) for x in ('Water','Rain','Raindrop')]
    rset=list(zip(rain,rain[1:]))
    nodes=range(len(names));roots=set(nodes)-{b for a,b in edges}
    tree={root:{root}|{p[-1] for p in paths(edges) if p[0]==root} for root in roots}
    logits=np.load(OUT/'logits.npz')
    grids={};params=[]
    for name in ('AST','PANNs'):
        raw=logits[name].astype(float)
        mu,sd=raw[:100].mean(),raw[:100].std()
        grids[name,'fit']=scores(expit((raw[100:]-mu)/sd))
        grids[name,'native']=scores(expit(raw[100:]))
        params.append(dict(name=name,mu=mu,sd=sd,min=float(raw[100:].min()),max=float(raw[100:].max())))
    a=grids['AST','fit']
    fixed=np.argsort(-a,axis=1,kind='stable')[:,:4]
    rs=[np.stack([np.random.default_rng(np.random.SeedSequence([seed,i])).choice(len(names),4,False)
                  for i in range(len(ids))]) for seed in range(36001,36011)]
    records={};monitor=[];branches=[];comparisons=[];examples=[];extras=[]
    history={(r['g'],r['t'],r['u']):r for r in map(json.loads,gzip.open(RUNS/'QARC-LONG-001/evidence/audio.samples.jsonl.gz'))}
    nchecked=0;num_direct=0
    for j,tau in enumerate(TAU):
        T=round(S*tau)
        base,positive,comp=classify(a,fixed,edges,T)
        for i in np.flatnonzero(positive):
            examples.append(event(i,ids[i],axis,names,edges,fixed,a,logits['AST'][100+i].astype(float),tau,grids['PANNs','fit']))
        for (name,kind),s in grids.items():
            own=np.argsort(-s,axis=1,kind='stable')
            for query,q in [('top'+str(k),own[:,:k]) for k in (1,2,4,8,16)]+[('fixedAST4',fixed)]+[('random'+str(36001+i),z) for i,z in enumerate(rs)]:
                d,k,comparable=classify(s,q,edges,T)
                dd,kk,_=direct(s,q,edges,T,True)
                assert np.array_equal(d,dd) and np.array_equal(k,kk),(name,kind,query,tau)
                num_direct+=len(ids)
                outside=~np.isin(q,rain).any(1)
                combos=dict(all=d|~d,no_rain=outside,no_rain_comparable=outside&comparable)
                for group,mask in combos.items():
                    monitor.append(dict(model=name,map=kind,query=query,tau=tau,group=group,**counts(d,k,mask)))
                tag=f'{name}-{kind}-{query}-{j}'
                records[tag]=np.column_stack([d,k,comparable,outside]).astype('u1')
                comparisons.append(dict(model=name,map=kind,query=query,tau=tau,common_D=int((d&base).sum()),enter=int((d&~base).sum()),
                    leave=int((base&~d).sum()),original_K=int(positive.sum()),preserved=int((positive&k).sum()),
                    gain_common=int((k&~positive&base).sum()),gain_new=int((k&~base).sum()),loss_common=int((positive&~k&d).sum()),loss_exit=int((positive&~d).sum())))
                if not query.startswith('random'):
                    for i in np.flatnonzero(k):
                        extras.append(dict(model=name,map=kind,query=query,tau=tau,key=ids[i],outside=int(outside[i]),
                            q=';'.join(names[x] for x in q[i]),blocking=';'.join('>'.join(names[z] for z in x) for x in paths(edges)
                                   if s[i,x[-1]]-s[i,x[0]]>EPS*(len(x)-1)+T*((x[-1] not in q[i])+(x[0] not in q[i])))))
        for root,parts in sorted(tree.items()):
            chains=[p for p in paths(edges) if p[0] in parts]
            present=np.isin(fixed,list(parts)).any(1)
            comparable=np.array([any(p[0] in row and p[-1] in row for p in chains) for row in fixed])
            rm=[e for e in edges if e[0] not in parts]
            rd,rk,_=classify(a,fixed,rm,T)
            branches.append(dict(root=names[root],tau=tau,query_touch=int(present.sum()),**counts(base,positive,comparable),
                K_given_touch=int((positive&present).sum()),D_given_touch=int((base&present).sum()),
                removed_edges=len(edges)-len(rm),D_removed=int(rd.sum()),K_removed=int(rk.sum()),lost=int((positive&~rk).sum()),gain=int((rk&~positive).sum())))
        variants=[[]]+[[e] for e in sorted(edges)]+[rset]
        for v,drop in enumerate(variants):
            rem=[e for e in edges if e not in drop]
            d,k,c=classify(a,fixed,rem,T)
            for i,u in enumerate(ids):
                r=history[v,j,u]
                assert (r['a'],r['d'],r['k'],r['c'])==(sorted(fixed[i]),d[i],k[i],c[i])
                nchecked+=1
            records[f'drop-{v}-{j}']=np.column_stack([d,k,c]).astype('u1')
    assert nchecked==19053 and len(examples)==len({x['key'] for x in examples})==7
    publish(OUT/'events.json',examples)
    csvout(OUT/'conditions.csv',monitor)
    csvout(OUT/'branches.csv',branches)
    csvout(OUT/'paired.csv',comparisons)
    csvout(OUT/'positive_nonrandom.csv',extras)
    np.savez_compressed(OUT/'records.npz',**records)
    publish(OUT/'receipt.json',dict(history_matched=nchecked,independent_graph_checks=num_direct,fit=params,
          shape='axis.json order. records.npz: model-map-query-tauIndex arrays D K comparable noRain; drop-variant-tauIndex D K comparable. 0/1/2 = .15/.2/.3.',
          files={p:digest(OUT/p) for p in ['PLAN.json','axis.json','logits.npz','conditions.csv','branches.csv','paired.csv','events.json','positive_nonrandom.csv','records.npz']}))
    print(nchecked,num_direct,'seconds',time.perf_counter()-tic)
    print([row for row in monitor if row['group']=='all' and row['query'] in ('top4','fixedAST4') and row['map']=='fit'])
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--assets',type=Path)
    main(ap.parse_args().assets)
