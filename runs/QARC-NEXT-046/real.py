"""Separate 043 verification. Offline default. --extract reads locally authorized caches."""
import json,sys,time,hashlib,gzip,collections
from pathlib import Path
H=Path(__file__).resolve().parent
R=H.parent
sys.path.insert(0,str(H))
from projection import shortest,positive
from verify import check,direct,sets
if not __debug__:raise RuntimeError('assertions required')
S=25*2**40
tau=S//5
src=R/'QARC-NEXT-043/positions.jsonl.gz'
pack=H/'proof-input.json.gz'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def extract(records,root):
    import numpy as np
    from scipy.special import expit
    score=root/'QARC-032-042/clip-v2/scores.npz'
    hierarchy=root/'public-rebuild-v1/papers/bbox_labels_600_hierarchy.json'
    fit=R/'QARC-NEXT-038/contrast.json'
    params=json.loads(fit.read_bytes())
    assert sha(score)=='10ca220929a1ca8bfa4aa0cbcbfd4b0e1d34d06c1b659a62dc8c80a1305b8eaa'
    with np.load(score) as f:
        ax=f['mids'].tolist()
        positions={hashlib.sha256(('QARC-LONG-001:OI:'+s).encode()).hexdigest()[:20]:i for i,s in enumerate(f['ids'])}
        keys=sorted({k for k,b in records})
        p=expit((f['cos'][[positions[k] for k in keys]].astype(float)-params['mu'])/params['sigma'])
        z=np.rint(p*2**40).astype('int64')*25
    pairs=set()
    def visit(u):
        for v in u.get('Subcategory',[]):
            if u['LabelName'] in ax and v['LabelName'] in ax:pairs.add((ax.index(u['LabelName']),ax.index(v['LabelName']),S//10))
            visit(v)
    visit(json.loads(hierarchy.read_bytes()))
    assert len(ax)==601 and len(pairs)==557
    for k,row in zip(keys,p):
        assert sorted(range(len(row)),key=lambda i:(-row[i],ax[i]))[:4]==records[k,0]['q']
    blob=dict(scores=dict(zip(keys,z.tolist())),edges=sorted(pairs),source_hashes={p.name:sha(p) for p in [src,score,hierarchy,fit]})
    with gzip.GzipFile(str(pack),'wb',mtime=0) as f:
        f.write(json.dumps(blob,separators=(',',':')).encode())

def main():
    start=time.perf_counter()
    records={(v['key'],v['b']):v for v in map(json.loads,gzip.open(src))}
    if '--extract' in sys.argv:extract(records,Path(sys.argv[sys.argv.index('--extract')+1]))
    data=json.load(gzip.open(pack))
    assert data['source_hashes'][src.name]==sha(src)
    edges=data['edges']
    D=shortest(601,edges)
    stats=collections.Counter()
    rows=[]
    for key,s in data['scores'].items():
        q=records[key,0]['q']
        exact=direct(s,edges,q,tau,S)
        gaps=positive(s,D)
        maximum=max((x for _,_,x in gaps),default=0)
        assert maximum<=2*tau
        stats['mild' if maximum<=tau else 'severe']+=1
        for b in [0,1]:
            row=records[key,b]
            truth=check(q,gaps,tau,b,exact)
            assert q==row['q'] and truth
            assert sum(v<=b for v in exact.values())==row['verified']['feasible_withdrawal_subsets']
            winner=frozenset(i for i,a in zip(q,row['methods']['exact'][0]) if not a)
            assert winner in truth
            M,P=frozenset.intersection(*truth),frozenset.union(*truth)
            stats['b%d_ties%d'%(b,len(truth))]+=1
            stats['b%d_M%d'%(b,len(M))]+=1
            rows.append(dict(key=key,b=b,sets=sets(truth),M=sorted(M),P=sorted(P),r=len(winner),max_gap=maximum))
    assert len(rows)==len(records)==162
    for a,b in zip(rows[::2],rows[1::2]):
        assert a['key']==b['key'] and b['r']==a['r']-1
        shadow = {frozenset(r)-{i} for r in a['sets'] for i in r}
        assert shadow==set(map(frozenset,b['sets']))
        stats['exact_shadow']+=1
    print('PASS',stats,'contracts',len(rows),'elapsed',time.perf_counter()-start)
    result=H/'families.json'
    out=dict(stats=stats,rows=rows,sha256={p.name:sha(p) for p in (src,pack,H/'real.py',H/'verify.py',H/'projection.py',H/'tree_dp.py')})
    if '--extract' in sys.argv:result.write_text(json.dumps(out,separators=(',',':'))+'\n',encoding='utf8')
    else:assert out==json.loads(result.read_bytes())
if __name__=='__main__':main()
