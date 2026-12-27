"""Export compact path obstructions on real events, plus original graph edge lists."""
from audit16 import *
def run():
    info=list(table(E/'confusion.csv'))
    graphs={}; sample=co.defaultdict(list)
    for cell,u,touched,dep,both,q,paths in rows(E/'positive-paths.jsonl.gz'):
        r=info[cell]
        ds='common' if r['dataset']=='OI' else r['dataset']
        sample[ds,r['model']].append((cell,u,q,paths))
    counts=co.Counter()
    def write():
        for (ds,m),events in sample.items():
            if ds=='old601':
                ids,axis,links,s=old(m)
            else:
                ids,axis,links,data,fixed,meta=load('OI' if ds=='common' else 'COCO',m)
                if ds=='common':
                    s=meta['grid']
                    if m=='siglip':
                        native=grid(expit(data['logits']))
                else:
                    p=next(b for b in read(V/'visual-run-index.json')['runs'] if b['dataset']==ds and b['model']==m)['calibration']
                    s=grid(expit((data['cos']-p['fit_mu'])/p['fit_sd']))
            g=Dag(axis,links)
            graphs[ds]=g.edges
            lookup={token('COCO' if ds=='coco' else 'OI',u):i for i,u in enumerate(ids)}
            for cell,u,q,paths in events:
                r=info[cell]
                score=(native if r['recipe']=='native' else s)[lookup[u]]
                blocked=[(set(q)&{p[0],p[-1]}) for p in paths]
                choice=next(c for size in (2,3) for c in itertools.combinations(range(len(paths)),size)
                            if not set.intersection(*(blocked[j] for j in c)))
                counts[len(choice)]+=1
                yield [cell,u,q,[[paths[j],int(score[paths[j][0]]),int(score[paths[j][-1]])] for j in choice]]
    dump_rows(E/'obstructions.jsonl.gz',write())
    dump(E/'edges-by-axis.json',graphs)
    print('Smallest certificates',dict(counts))
def verify():
    cells=list(table(E/'confusion.csv'))
    edges={ds:set(map(tuple,v)) for ds,v in read(E/'edges-by-axis.json').items()}
    n=0
    for rec,original in zip(rows(E/'obstructions.jsonl.gz'), rows(E/'positive-paths.jsonl.gz'),strict=True):
        cell,u,q,cert=rec
        assert [cell,u]==original[:2] and q==original[5]
        r=cells[cell]
        ds='common' if r['dataset']=='OI' else r['dataset']
        t,ep=int(r['tau_grid']),int(r['epsilon_grid'])
        sets=[]
        for p,x,y in cert:
            assert all(pair in edges[ds] for pair in zip(p,p[1:]))
            assert 0<=x<=SCALE and 0<=y<=SCALE
            assert y-x>ep*(len(p)-1)+t*((p[0] not in q)+(p[-1] not in q))
            sets.append(set(q)&{p[0],p[-1]})
        assert 2<=len(sets)<=3 and all(sets) and not set.intersection(*sets)
        if len(sets)==3:
            assert all(a&b for a,b in itertools.combinations(sets,2))
        n+=1
    print('Verified obstruction paths, endpoint scores and empty intersection',n)
if __name__=='__main__':
    if '--public' not in sys.argv:
        check()
        run()
    verify()
