"""Public independent replay. No imports from experiment solvers. Requires NumPy."""
from pathlib import Path
import csv,itertools,collections,gzip,json,hashlib
import numpy as np
if not __debug__:raise RuntimeError('assertions required')
H=Path(__file__).resolve().parent
def read(name):return json.loads((H/name).read_bytes())
def sha(name):return hashlib.sha256((H/name).read_bytes()).hexdigest()
def rows(name):
    with (H/name).open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def forest(ds,pairs):
    a=read(ds+'-forest.json')
    assert sha(ds+'-supports.jsonl.gz')==a['support_sha']
    D={int(v):choices for v,choices in a['domains'].items()}
    sel={int(v):u for v,u in a['after']['choices'].items()}
    assert set(sel)==set(D) and all(sel[v] in D[v] for v in D)
    projected=[];lost=[];tested=0
    with gzip.open(H/(ds+'-supports.jsonl.gz')) as f:
        for i,(c,u,q,paths,cubes,scope,allowed) in enumerate(map(json.loads,f)):
            assert len(q)==len(set(q)) and paths
            active=sorted({v for ends,need in paths for v,r in need})
            assert set(scope)<=set(active)
            for ends,need in paths:
                assert set(ends)&set(q) and all(r in D[v] for v,r in need)
            def retained(choice):
                return all(any(v not in ends and all(choice[b]==z for b,z in req) for ends,req in paths) for v in q)
            poss={v:set() for v in active}
            for vals in itertools.product(*(D[v] for v in active)):
                choice=dict(zip(active,vals));tested+=1
                good=retained(choice)
                assert good==any(all(choice[b]==r for b,r in s) for s in cubes)
                assert good==([choice[v] for v in scope] in allowed)
                if good:
                    for v in active:poss[v].add(choice[v])
            projected.append(poss)
            if not retained(sel):lost.append(i)
    used=set()
    for v,i,A,j,B in pairs:
        assert i!=j and i not in used and j not in used
        assert set(A)==projected[i][v] and set(B)==projected[j][v] and not set(A)&set(B)
        used.update((i,j))
    assert len(projected)==a['events'] and tested==a['local_checks']
    assert len(pairs)==len(lost)==a['before']['loss']==a['after']['loss'] and lost==a['after']['lost']
    print(ds,'records, local choices, projection lower, feasible upper',len(projected),tested,len(pairs),len(lost))
def main():
    P=read('PLAN.json');tables=rows('cells.csv')
    cells={(v['graph'],v['model'],int(v['k']),float(v['tau']),v['weight']):v for v in tables}
    budgets={(v['graph'],v['model'],int(v['k']),float(v['tau']),v['weight'],int(v['budget'])):v for v in rows('budgets.csv')}
    asserts=0;finite=0;miss=collections.Counter();tot=0;distinct=set()
    for ds,ms in P['datasets'].items():
        for m in ms:
            name=ds+'-'+m
            rec=read(name+'.json')
            assert sha(name+'.npz')==rec['sha256'] and sha('PLAN.json')==rec['input']['plan'] and sha('evaluate.py')==rec['input']['implementation']
            with np.load(H/(name+'.npz'),allow_pickle=False) as f:q={k:f[k] for k in f.files}
            assert len(set(q['keys']))==P['samples'][ds]
            assert hashlib.sha256(q['q'].astype('<i8').tobytes()).hexdigest()==rec['input']['q']
            for ik,k in enumerate(P['k']):
                for it,t in enumerate(P['tau']):
                    g=q['cost'][ik,it];ok=q['feasible'][ik,it].astype(bool)
                    finite+=int(ok.sum());tot+=len(ok)
                    assert np.all(g[~ok]==-1) and np.all(g[ok]>=0) and np.all(g[ok,:,0:1]<=g[ok,:,1:])
                    assert (q['release'][ik,it]==q['actual'][ik,it]).all()
                    codes=q['actual'][ik,it].astype(np.int64)
                    assert (codes<1<<k).all()
                    counts=np.unpackbits(codes.astype('<u4').view(np.uint8).reshape(len(ok),7,4),axis=-1).sum(-1)
                    assert np.array_equal(counts[ok][:,[1,0,0,4]],g[ok,0])
                    for h,w in enumerate(P['costs']):
                        key=ds,m,k,t,w;rec=cells[key];asserts+=1
                        opt,old,release,new=g[:,h].T
                        assert int(rec['N'])==len(ok) and int(rec['feasible'])==int(ok.sum())
                        assert int(rec['greedy_gap'])==sum(old>opt) and int(rec['reduced_gap'])==sum(new>opt)
                        miss[w]+=int((old>opt).sum())
                        if h==0:distinct.update(q['keys'][old>opt])
                        for b in [0,1,2,3,4,8,16,32]:
                            row=budgets[key+(b,)]
                            for label,v in [('exact',opt),('baseline',old),('reduced',new)]:
                                assert int(row[label])==np.count_nonzero((v<=b)&ok)
    assert len(cells)==len(tables)==asserts and len(budgets)==8*asserts
    r=read('analysis.json')
    assert (tot,finite,len(distinct))==(r['N'],r['finite'],r['unique_baseline_missed']['unit'])
    d=read('diagnostic.json')
    assert d['full_unit_count']==miss['unit']
    assert sha('prefix01.csv')==sha('prefix.csv')
    for e in d['detail']:
        clauses=[set(v[-1]) for v in e['blockers']]
        forced=set.union(*(z for z in clauses if len(z)==1)) if any(len(z)==1 for z in clauses) else set()
        left=[z for z in clauses if not z&forced]
        assert forced==set(e['forced'])
        def feasible_cost(U,w):
            if not U:return 0
            return min(w[i]+feasible_cost([z for z in U if i not in z],w) for i in U[0])
        for h,w in enumerate(e['weights']):
            assert sum(w[i] for i in forced)+feasible_cost(left,w)==e['cost'][h][0]
            for j,b in enumerate([h+1,0,0,h+4]):
                a={i for i in range(e['k']) if (e['changes'][b]>>i)&1}
                assert all(z&a for z in clauses) and sum(w[v] for v in a)==e['cost'][h][j]
    print('cost cells, budgets, rows, finite, unit unique, gaps',asserts,len(budgets),tot,finite,len(distinct),dict(miss))
    for ds,pairs in read('packs.json').items():forest(ds,pairs)
    print('PASS conditional on released masks, blockers and support lists. Private input replay is separate.')
if __name__=='__main__':main()
