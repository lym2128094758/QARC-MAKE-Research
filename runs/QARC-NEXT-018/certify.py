"""Search every ordered reachable pair from raw arcs, then every pair of conflicts."""
from inputs import *
from collections import deque,Counter
import zipfile
def native_fp():
    book=defaultdict(list)
    perm=list(itertools.permutations(range(4)))
    with zipfile.ZipFile(ev('013')/'query-order.zip') as z:
        for tier in ['primary','expanded']:
            stem='cal-OI-siglip-'+tier
            for r,b in zip(lines(R/'QARC-LONG-001/evidence'/(stem+'.samples.jsonl.gz')),z.read(stem+'.order'),strict=True):
                if r['r']=='native' and r['q']=='fixed':
                    book[round(r['t']*S)].append([r['u'],[r['a'][v] for v in perm[b]],int(r['d']),int(r['k'])])
    return {t:fp(v) for t,v in book.items()}
@lru_cache(None)
def bfs(ds):
    axis,edges=graph(ds)
    adj=[[] for _ in axis]
    for a,b in edges:adj[a].append(b)
    paths=[]
    for a in range(len(axis)):
        queue=deque([[a]]);seen={a}
        while queue:
            p=queue.popleft()
            for b in adj[p[-1]]:
                if b not in seen:
                    seen.add(b);queue.append(p+[b]);paths.append(p+[b])
    return paths,np.array([p[0] for p in paths]),np.array([p[-1] for p in paths]),np.array([(len(p)-1)*EPS for p in paths])
def run():
    details=[];allrows=[];audits=[];summary=[]
    for ds,native in [('common',False),('old601',False),('coco',False),('common',True)]:
        events,rows=rebuild(ds,native=native)
        if native:
            ref=native_fp()
            for r in rows:
                r['archive']=ref[r['tau_grid']]
                assert r['archive']==r['digest']
        elif ds!='coco':
            keys=[[c,u,q,t,sha256(s.astype('<i8').tobytes()).hexdigest()] for c,u,q,t,s in events]
            assert fp(keys)==read(O/(ds+'.json'))['event_sha']
        audits.extend(rows)
        paths,a,b,cost=bfs(ds)
        counts=Counter()
        for c,u,q,t,s in events:
            budget=np.full(len(s),t,dtype=np.int64);budget[q]=0
            slack=s[b]-s[a]-cost-budget[a]-budget[b]
            bad=[[paths[i],int(slack[i])] for i in np.flatnonzero(slack>0)]
            sets=[set(q)&{p[0],p[-1]} for p,m in bad]
            assert sets and all(sets) and not set.intersection(*sets)
            pairs=[(i,j) for i,j in itertools.combinations(range(len(sets)),2) if sets[i].isdisjoint(sets[j])]
            length=2 if pairs else 3
            if not pairs:
                tri=next(ix for ix in itertools.combinations(range(len(sets)),3) if not set.intersection(*(sets[i] for i in ix)))
                details.append(dict(cell=c,key=u,graph=ds,q=q,t=t,reachable=len(paths),conflicts=bad,
                    sets=[sorted(v) for v in sets],pairs_checked=len(sets)*(len(sets)-1)//2,triple=tri,
                    score_sha=sha256(s.astype('<i8').tobytes()).hexdigest()))
            counts[length]+=1
            allrows.append([c,u,q,t,length,bad])
        record=dict(graph=ds,native=native,N=sum(x['N'] for x in rows),reachable=len(paths),events=len(events),two=counts[2],three=counts[3])
        summary.append(record);print(record,flush=True)
    assert len(set((c,u) for c,u,*_ in allrows))==len(allrows)
    gz('conflicts.jsonl.gz',sorted(allrows))
    save('three.json',dict(summary=summary,details=details,audit=audits))
    print('total',len(allrows),'triple',len(details),'cells/strata',len(audits))
if __name__=='__main__':run()
