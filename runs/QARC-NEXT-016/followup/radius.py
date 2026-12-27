"""Check a query-dependent, restricted singleton-radius criterion on cached real scores."""
from shared import *
def criterion(g,s,q):
    # Worst pair on any path, and worst pair with at least one endpoint in Q.
    upper=s.copy()
    lower=s.copy()
    for a,b in g.levels:
        np.minimum.at(upper,(slice(None),b),upper[:,a]+EPS)
    for a,b in reversed(g.levels):
        np.maximum.at(lower,(slice(None),a),lower[:,b]-EPS)
    endpoint=np.maximum(s-upper,lower-s)
    return endpoint.max(1),np.take_along_axis(endpoint,q,axis=1).max(1)
def reference(g,s,q,t,r):
    # Another implementation: fixed-point iteration over original edges, no reachability table.
    assert q.shape[1]==4 and (np.diff(np.sort(q,axis=1),axis=1)>0).all()
    valid=np.ones(len(s),bool)
    for j in range(q.shape[1]):
        lo=np.maximum(0,s-t); hi=np.minimum(SCALE,s+t)
        z=np.arange(len(s)),q[:,j]
        lo[z]=np.maximum(0,s[z]-r); hi[z]=np.minimum(SCALE,s[z]+r)
        for _ in range(g.n+1):
            before=hi.copy()
            np.minimum.at(hi,(slice(None),g.child),before[:,g.parent]+EPS)
            if np.array_equal(before,hi):
                break
        else:
            raise RuntimeError('edge relaxation did not stabilize')
        valid&=(hi>=lo).all(1)
    return valid
def run():
    begin=time.perf_counter()
    index={a['file']:a['sha256'] for a in read(V/'l1-run-index.json')}
    index['audio-l1.raw.jsonl.gz']=read(V/'audio-score-summary.json')['raw_sha256']['audio-l1']
    summary=[]; evidence=[]
    for ds,m in [('common','siglip'),('common','vit'),('common','oidv2'),('coco','vit'),
                 ('coco','rn50'),('coco','siglip'),('audio','ast')]:
        ids,axis,edge,s,fixed,native=pack(ds,m)
        g=Dag(axis,edge)
        src=f'l1-{ds}-{m}.raw.jsonl.gz' if ds!='audio' else 'audio-l1.raw.jsonl.gz'
        by={(r['id'],r['t']):r for r in rows(bound(V/src,index[src]))}
        assert len(by)==3*len(ids)
        unit=[token({'common':'OI','coco':'COCO','audio':'FSD'}[ds],i) for i in ids]
        order=tops(s,axis)
        tracks=[('archive-own',s,order)]
        if native is not None:
            tracks += [('fivefold-fixed',s,tops(fixed,axis)),('native-fixed',native,tops(fixed,axis))]
        for mode,score,q in tracks:
            maximum,incident=criterion(g,score,q)
            for ti,t in enumerate(TAU):
                if mode=='archive-own':
                    orig=[by[i,ti] for i in ids]
                    assert all(r.get('q',r.get('query'))==v.tolist() for r,v in zip(orig,q,strict=True))
                for radius in DELTA:
                    pred=(maximum<=2*t)&(incident<=t+radius)
                    ref=np.concatenate([reference(g,score[b:b+256],q[b:b+256],t,radius) for b in range(0,len(q),256)])
                    archive=None
                    if mode=='archive-own':
                        archive=np.array([all(x is not None and x<=radius for x in r['single']) for r in orig])
                    bad=ref!=pred
                    if archive is not None:
                        bad|=ref!=archive
                    if bad.any():
                        j=int(np.flatnonzero(bad)[0])
                        fail('radius',dict(ds=ds,m=m,mode=mode,t=ti,r=int(radius),unit=unit[j],pred=int(pred[j]),ref=int(ref[j])))
                    key=len(summary)
                    bg=maximum<=2*t
                    summary.append(dict(cell=key,graph=ds,model=m,query=mode,tau=t/SCALE,radius=radius/SCALE,N=len(ids),
                        background=int(bg.sum()),eligible=int(pred.sum()),threshold_wrong=int((bg&~pred).sum()),
                        mismatch_edge=int((pred!=ref).sum()),mismatch_archive=None if archive is None else int((ref!=archive).sum())))
                    evidence.extend([key,u,int(maximum[j]),int(incident[j]),int(pred[j]),int(ref[j]),
                        None if archive is None else int(archive[j]),q[j].tolist()] for j,u in enumerate(unit))
            print(ds,m,mode,len(evidence),round(time.perf_counter()-begin,2),flush=True)
    csv_out(OUT/'radius.csv',summary)
    dump_rows(OUT/'radius.jsonl.gz',evidence)
    print('rows',len(evidence),'source',sha(Path(__file__)),'seconds',time.perf_counter()-begin)
if __name__=='__main__':
    bind()
    run()
