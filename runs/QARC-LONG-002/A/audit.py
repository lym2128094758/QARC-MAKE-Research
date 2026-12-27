"""Recompute primary sample statuses from raw arcs. Reconstruct order and fit independently."""
from engine import *
from run import jobs,seal
def reference_top(z,axis):
    rank=np.argsort(axis)
    return rank[np.argsort(-z[:,rank],axis=1,kind='stable')[:,:4]]
def check_score(x,fit,meta,ids,obj):
    # Reconstruct using sealed moments, and compare with row-indexed training moments.
    f,s=obj['method'],obj['seed']
    if f=='base':f='independent'
    if f=='independent':idx=np.arange(len(fit))
    elif f=='upload':
        values=meta['uploaders'];groups=sorted(set(values))
        sample=rng('upload',s,'FSD').choice(groups,len(groups),True)
        idx=np.concatenate([np.flatnonzero(np.asarray(values)==v) for v in sample])
    else:
        names=ids if f=='crossfit5' else meta['fit_ids']
        ranked=sorted(range(len(names)),key=lambda k:hashlib.sha256(f'{f}|{s}|{names[k]}'.encode()).digest())
        idx=np.zeros(len(names),int)
        for i,j in enumerate(ranked):idx[j]=i%5
        if f=='subset':idx=np.array(ranked[:len(names)*4//5])
    params=obj['independent'] if f=='independent' else obj
    assert arr(idx.astype('<i8'))==params['fold_or_draw']
    out=np.zeros_like(x)
    err=0
    for j,(n,mu,sd) in enumerate(params['params']):
        a=(x if f=='crossfit5' else fit)[idx!=j] if f in ['crossfit5','ensemble'] else fit[idx]
        assert len(a)==n
        sm=np.sum(a,axis=1,dtype=np.float64)
        h=math.fsum(sm)/a.size
        sd2=math.sqrt(math.fsum(np.sum((a-h)**2,axis=1))/a.size)
        err=max(err,abs(h-mu),abs(sd2-sd))
        if f=='crossfit5':out[idx==j]=expit((x[idx==j]-mu)/sd)
        else:out+=expit((x-mu)/sd)
    if f=='ensemble':out/=5
    assert err<1e-10
    return grid(out),err
def raw_gate(s,q,graph,ix):
    # Original-edge upper propagation. No endpoint distances, graph closure, or intersection masks.
    x=s[ix].T.copy();qa=q[ix].T.copy();r=np.arange(len(ix))
    def check(kind,v):
        lo=np.maximum(x-S//5,0);hi=np.minimum(x+S//5,S)
        if kind=='one':lo[qa,r]=hi[qa,r]=x[qa,r]
        lo[v,r]=0;hi[v,r]=S
        for u,w in graph:hi[w]=np.minimum(hi[w],hi[u]+E)
        return (hi>=lo).all(axis=0)
    d=np.logical_and.reduce([check('single',v) for v in qa])
    k=d&~np.logical_or.reduce([check('one',v) for v in qa])
    inf=~check('all',qa)
    return np.column_stack([d,k,inf])
def audit(ds,m):
    ids,axis,links,x,fit,fixed,meta=load(ds,m)
    n=len(ids)
    rank=np.argsort([key('external-check',100,i).hex() for i in ids])
    err=checked=changes=total=0
    base={}
    for f,s in jobs(ds):
        file=H/'shards'/(ds+'-'+m)/(f+'-'+str(s)+'.json.gz')
        assert digest(file)==file.with_suffix('').with_suffix('.sha256').read_text().strip()
        obj=json.loads(gzip.decompress(file.read_bytes()))
        if f in ('base','crossfit5','ensemble','subset','upload'):
            z,d=check_score(x,fit,meta,ids,obj);err=max(err,d)
        if f=='base':
            independent=z
            historic=meta['grid'] if ds=='OI' else independent
            assert obj['keys']==[token(ds,i) for i in ids]
        if f=='random':
            query=[]
            for i in ids:
                seed=int(hashlib.sha256(f'random|{s}|{i}'.encode()).hexdigest()[:16],16)
                query.append(np.random.Generator(np.random.PCG64(seed)).choice(len(axis),4,replace=False))
            query=np.array(query)
        if f=='delete':permuted=sorted(links,key=lambda pair:key('delete',s,'|'.join(pair)))
        for c in obj['cells']:
            if c['tau']!=20:continue
            tr=c['track']
            scores=independent if tr=='independent' else historic if f in ('base','delete','random') else z
            q=query if tr=='random' else reference_top(fixed if tr.startswith('drop') or tr=='fixed' else scores,axis)
            assert arr(q.astype('<i4'))==c['query_sha'] and arr(scores)==c['score_sha']
            assert all(len(set(row))==4 for row in q)
            edges=graph(axis,permuted[len(links)*int(tr[4:])//100:] if f=='delete' else links)[0]
            assert abbreviated(edges)==c['graph_sha']
            bits=np.column_stack([unpacked(b,n) for b in c['bits']])
            if f=='base':base[tr]=bits
            change=(bits!=base[c['ref']]).any(axis=1)
            test=np.unique(np.r_[np.flatnonzero(bits[:,1]|change),rank[~bits[rank,1]][:100]])
            actual=raw_gate(scores,q,edges,test)
            assert np.array_equal(actual,bits[test]),(file.name,tr,test[(actual!=bits[test]).any(1)].tolist())
            checked+=len(test);changes+=int(change.sum());total+=1
    print('PASS',ds,m,'primary',total,'reverse+forward crosschecks',checked,'changes including infeasible',changes,'max moment abs err',err,flush=True)
    return [ds,m,total,checked,changes,err]
if __name__=='__main__':
    results=[audit(ds,m) for ds,models in plan['datasets'].items() for m in models]
    dump(H/'audit.json',results)
