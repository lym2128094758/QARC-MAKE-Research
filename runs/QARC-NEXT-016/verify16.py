"""Replay public counts and constructor-independent two/three-path evidence. Standard library."""
from pathlib import Path
from collections import Counter,defaultdict
from itertools import combinations
import json,gzip,csv,hashlib,sys
H=Path(__file__).resolve().parent
E=H/'evidence'
def lines(name):
    with gzip.open(E/(name+'.jsonl.gz'),'rt',encoding='utf8') as f:
        yield from map(json.loads,f)
def csvrows(name):
    with (E/(name+'.csv')).open(encoding='utf8') as f:
        yield from csv.DictReader(f)
def main():
    if not __debug__:
        raise RuntimeError('Use Python without -O')
    cells=list(csvrows('confusion'))
    summary=Counter(); counts=defaultdict(Counter); members=defaultdict(set)
    group={}
    for c,u,q,d,p,a,k,m,di,path in lines('members'):
        r=cells[c]
        assert len(q)==len(set(q))==int(r['actual_k']) and d==p==a and k<=d
        assert 0<=di<=m and (not path)==(m==0)
        bg=int(m<=2*int(r['tau_grid']))
        if len(q)>=3:
            assert bg==d
        assert u not in members[c]
        members[c].add(u)
        if r['source']=='010' and int(r['design_k'])>=3:
            group.setdefault((r['dataset'],r['model'],r['tau']),defaultdict(set))[c].add((u,d))
        counts[c].update(N=1,D=d,K=k,TP=d,TN=1-d,threshold_only_FN=int(d>bg),threshold_only_FP=int(d<bg))
        summary['rows']+=1
    for c,r in enumerate(cells):
        assert counts[c] and all(counts[c][k]==int(r[k]) for k in counts[c])
    assert len(group)==21 and sum(map(len,group.values()))==85
    for bags in group.values():
        assert all(v==next(iter(bags.values())) for v in bags.values())
    del members
    for rec in lines('k2-search'):
        ds,m,kind,t,u,q,gap,p=rec
        assert q==[p[0],p[-1]] and gap>2*round(t*25*2**40)
        summary['k2_posthoc']+=1
    events={}
    for a,b in zip(lines('positive-paths'),lines('forest'),strict=True):
        c,u,touch,dep,both,q,paths=a
        assert b[:2]==a[:2] and b[2] and all(z in paths for z in b[2])
        parent={}
        for p in b[2]:
            for x,y in zip(p,p[1:]):
                assert parent.setdefault(y,x)==x
        labels=[{p[0],p[-1]}&set(q) for p in paths]
        assert all(labels) and not set.intersection(*labels)
        assert not set.intersection(*[{p[0],p[-1]}&set(q) for p in b[2]])
        size=2 if any(x.isdisjoint(y) for x,y in combinations(labels,2)) else 3
        if size==3:
            assert any(len(x|y|z)==3 and not x&y&z for x,y,z in combinations(labels,3))
        summary[f'minimum_paths_{size}']+=1
        events[c,u]=dep
    loss=set()
    switches=Counter()
    for c,u,a,b,d,k,f,h,paths in lines('edge-switches'):
        assert d<=f and (d<f or k>h) and (not d or h<=k)
        if k>h:
            loss.add((c,u))
        switches[c,a,b]+=1
    assert loss=={x for x,y in events.items() if y}
    for r in csvrows('deletions'):
        assert switches[tuple(int(r[k]) for k in ['cell','parent_id','child_id'])]==int(r['raw_checked'])
        assert int(r['D'])+int(r['entry_D'])==int(r['after_D'])
        assert int(r['K'])+int(r['entry_K'])-int(r['loss_common'])==int(r['after_K'])
    summary.update(event_keys=len(events),loss_keys=len(loss),switches=sum(switches.values()))
    for r in lines('contracts'):
        p,q=r['pair']
        assert p['W']==r['L0'] and q['W']==p['W']-1 and not p['edits']
        summary.update(contract_pairs=1,strict_empty=int(p['W']==4))
    assert summary['contract_pairs']==378 and summary['rows']==1278655
    for r in lines('siglip'):
        p=r['path']; q=r['end_scores']
        assert len(p)==len(q)
        assert (q[-1]-q[0]-(len(q)-1)*((25*2**40)//10) if p else 0)==r['M']
        assert (r['M']<=2*round(r['t']*25*2**40))==r['D']
    print(json.dumps(dict(summary),indent=2))
if __name__=='__main__':
    if '--hash' in sys.argv:
        for rec in (H/'SHA256SUMS').read_text(encoding='utf8').splitlines():
            expected,rel=rec.split('  ',1)
            with (H/rel).open('rb') as f:
                if hashlib.file_digest(f,'sha256').hexdigest()!=expected:
                    raise ValueError(rel)
        print('SHA-256 verified')
    main()
