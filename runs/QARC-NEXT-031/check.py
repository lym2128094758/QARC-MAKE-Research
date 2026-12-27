"""Run with Python 3.12, no network or weights. Write JSON to stdout."""
import sys, csv, gzip, hashlib, itertools, json, math, random
from pathlib import Path
from collections import defaultdict
import numpy as np

root = Path(__file__).resolve().parents[1]
digests = {}
eligible = set()
def source(name):
    path = root / ('QARC-' + name)
    digests[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return path

def rows(name):
    with gzip.open(source(name)) as f:
        return list(map(json.loads, f))

def rates(a, mask):
    return float(a[mask].mean()) if mask.any() else None

def bounds(diff, y, c):
    # p(exact retained) minus p(control retained)
    pos, neg = -diff, c*diff
    fixed = np.where(y == 1, pos, neg)
    return np.stack([np.where(y < 0, fun(pos, neg), fixed).mean(axis=1)
                     for fun in (np.minimum, np.maximum)], axis=1)

def check_bounds():
    for c in [.5,1,2]:
        for y in itertools.product([-1,0,1], repeat=4):
            d = np.array([[.24, -.4, 0, 1.]])
            outcomes = [np.where(z,-d,c*d).mean() for z in
                        itertools.product(*[(0,1) if a<0 else (a,) for a in y])]
            assert np.allclose(bounds(d,np.array([y]),c),[min(outcomes),max(outcomes)])

def m5(extra):
    raw = rows('NEXT-014/evidence/per-contract.jsonl.gz')
    groups = defaultdict(list)
    for r in raw:
        assert len(r['q'])==len(set(r['q']))==4
        assert r['feasible_random']==len(r['random_masks'])==50
        assert r['feasible_deterministic']==3
        for j,q in enumerate(r['q']):
            key=(r['dataset'],r['u'],q)
            if key in extra:
                assert r['labels'][j]==-1
                r['labels'][j]=extra[key]
        common = 15
        for mask in list(r['deterministic'].values()) + r['random_masks']:
            assert 0<=mask<=15
            common &= mask
        assert common == r['full'] == 0
        groups[(r['dataset'],r['model'],r['delta'])].append(r)
    assert len(raw)==756 and len(groups)==10
    results = {}
    for key,records in sorted(groups.items()):
        n=len(records)
        assert len({r['u'] for r in records})==n
        y=np.array([r['labels'] for r in records])
        assert set(y.flat)<={-1,0,1}
        ps={}
        for name in ['exact','lowest','violation','random50']:
            masks=np.array([r['random_masks'] if name=='random50' else
                            [r['deterministic'][name]] for r in records])
            ps[name]=((masks[:,:,None] >> np.arange(4)) & 1).mean(axis=1)
        assert np.allclose(ps['random50']*50,[r['retained_in_random_draws'] for r in records])
        rng=random.Random(31001)
        indices=np.array([rng.choices(range(n),k=n) for _ in range(2000)])
        data={'images':n,'positive':int((y==1).sum()),'negative':int((y==0).sum()),
              'unknown':int((y<0).sum()),'unknown_share':float((y<0).mean()),'methods':{}}
        for name,p in ps.items():
            entry={'coverage':float(p.mean()),'retain_positive':rates(p,y==1),
                   'retain_negative':rates(p,y==0),'retain_unknown':rates(p,y<0)}
            data['methods'][name]=entry
            if name=='exact': continue
            for c in (.5,1,2):
                delta=ps['exact']-p
                b=bounds(delta,y,c)
                entry[str(c)]={'identified_outer':b.mean(axis=0).tolist(),
                  'endpoint_percentiles_rows_025_975':np.quantile(b[indices].mean(axis=1),[.025,.975],axis=0).tolist()}
        results['/'.join(map(str,key))]=data
    for ds in ['old','coco']:
        w=rows('LONG-002/F/'+ds+'-withdraw.jsonl.gz')
        for b in (0,1):
            group=results[f'{ds}/vit/{b}']
            v=[r for r in w if r['b']==b]
            assert len(v)==group['images']==len({r['key'] for r in v})
            for r in v:
                feasible=r['feasible_masks']
                costs=[next(i for i in range(5) if sum(perm[:i]) in feasible)
                       for perm in itertools.permutations([1,2,4,8])]
                assert costs==r['all_costs'] and min(costs)==r['exact']
            for method,col in zip(('exact','lowest','violation','random50'),('exact','low','violation','historical50')):
                assert math.isclose(1-np.mean([r[col] for r in v])/4,group['methods'][method]['coverage'])
            group['uniform24_coverage']=1-float(np.mean([r['all_costs'] for r in v]))/4
    return results

def annotation(raw):
    # Keep anonymized keys within each dataset namespace. No cross-axis merging.
    queue=defaultdict(set)
    for r in raw:
        for j,(label,q) in enumerate(zip(r['labels'],r['q'],strict=True)):
            if label!=-1: continue
            unit=(r['dataset'],r['u'],q)
            queue['all'].add(unit)
            keep=(r['deterministic']['exact']>>j)&1
            for name in ['lowest','violation','random50']:
                count=r['retained_in_random_draws'][j] if name=='random50' else 50*((r['deterministic'][name]>>j)&1)
                if count!=50*keep:
                    queue[name].add(unit)
    eligible.update(queue['violation'])
    if '--blind' in sys.argv:
        print('dataset,u,q,label')
        for ds,u,q in sorted(queue['violation']):
            print(f'{ds},{u},{q},')
        raise SystemExit
    return {k:{ds:sum(u[0]==ds for u in us) for ds in ['old','coco','common']}
            for k,us in queue.items()}

def legacy():
    p=Path(sys.argv[1])
    assert hashlib.sha256(p.read_bytes()).hexdigest()=='69c4302c5a6feed5779a1a93f2cd205c732e06e0b040e3441cf1e8c630072a38'
    with p.open(encoding='utf8') as f:
        manifest=list(csv.DictReader(f))
    a={Path(r['path']).stem:r['sha256'] for r in manifest if r['scope']=='primary_sample_image'}
    with source('NEXT-002/evidence/images.csv').open(encoding='utf8') as f:
        b={r['ImageID']:r['sha256'] for r in csv.DictReader(f)}
    assert len(a)==len(b)==3000
    assets=json.loads(source('NEXT-001/evidence/asset-preflight.json').read_bytes())['assets']
    assert all(any(x['path']==key and x['sha256']==row['expected_sha256'] for x in manifest)
               for key,row in assets.items())
    out={'same_id':len(a.keys()&b.keys()),'same_id_and_bytes':len(a.items()&b.items()),
         'same_hash_any_id':len(set(a.values())&set(b.values())),'assets_crosschecked':len(assets)}
    if len(sys.argv)>2 and not sys.argv[2].startswith('--'):
        # Optional local check. Only inspect paths explicitly listed by the frozen manifest.
        folder=Path(sys.argv[2]).resolve()
        out['local']={}
        for key,row in assets.items():
            file=(folder/key).resolve()
            if not file.is_relative_to(folder): raise ValueError(key)
            result='missing'
            if file.is_file():
                with file.open('rb') as f:
                    result='match' if hashlib.file_digest(f,'sha256').hexdigest()==row['expected_sha256'] else 'mismatch'
            out['local'][key]=result
    return out

def audio():
    sample=rows('LONG-001/evidence/audio.samples.jsonl.gz')
    stats=json.loads(source('LONG-001/evidence/audio.statistics.json').read_bytes())
    partitions=defaultdict(dict)
    for r in sample:
        cell=partitions[r['g'],r['t']]
        assert r['u'] not in cell and r['k']<=r['d']
        cell[r['u']]=r
    assert len(partitions)==87 and len(sample)==19053
    base=set(partitions[0,0])
    def events(g,t):
        return {k for k,r in partitions[g,t].items() if r['k']}
    for x in stats['variants']:
        g,t=x['variant'],[.15,.2,.3].index(x['tau'])
        cell=partitions[g,t]
        assert set(cell)==base and len(base)==219
        assert sum(r['d'] for r in cell.values())==x['D'] and len(events(g,t))==x['K']
        assert all(row['a']==partitions[0,t][k]['a'] for k,row in cell.items())
    positives=set().union(*(events(0,t) for t in range(3)))
    assert positives=={r['u'] for r in stats['positive']}
    first=partitions[0,0]
    outside={u for u,r in first.items() if not r['rain'] and r['c']}
    assert all({u for u,r in partitions[0,t].items() if not r['rain'] and r['c'] and r['d']}==outside for t in range(3))
    assert not (outside & positives)
    with source('NEXT-010/evidence/audio-cells.csv').open(encoding='utf-8-sig') as f:
        fam=list(csv.DictReader(f))
    assert len(fam)==24
    return {'unique_original':len(positives),'outside_n':len(outside),'outside_k':0,
            'one_sided_95_binomial_upper':1-.05**(1/len(outside)),
            'positive_cells':[[x['family'],x['k'],x['tau'],x['K']] for x in fam if int(x['K'])],
            'deletions':[{'edges':x['removed'],'K':[len(events(x['variant'],t)) for t in range(3)],
            'lost':[len(events(0,t)-events(x['variant'],t)) for t in range(3)]}
            for x in stats['variants'] if x['tau']==.2]}

if __name__=='__main__':
    if not __debug__: raise RuntimeError('Run without -O')
    check_bounds()
    targets=annotation(rows('NEXT-014/evidence/per-contract.jsonl.gz'))
    extra={}
    if '--labels' in sys.argv:
        file=Path(sys.argv[sys.argv.index('--labels')+1])
        digests['supplement']=hashlib.sha256(file.read_bytes()).hexdigest()
        with file.open(encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                if not r['label'].strip(): continue
                key=(r['dataset'],r['u'],int(r['q']))
                assert key in eligible and key not in extra and r['label'] in ('0','1')
                extra[key]=int(r['label'])
    print(json.dumps(dict(m5=m5(extra),audio=audio(),legacy=legacy(),annotation=targets,
                          added_labels=len(extra),sha256=digests),indent=2,sort_keys=True,allow_nan=False))

