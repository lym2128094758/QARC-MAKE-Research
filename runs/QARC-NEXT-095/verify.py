"""Independent count audit. No external dependencies or raw-media access."""
import csv, json, collections
from pathlib import Path
from fractions import Fraction as F
base=Path(__file__).resolve().parents[1]
def path(n): return base/('QARC-NEXT-'+n)
def rows(n):
    with path(n+'.csv').open(encoding='utf-8-sig',newline='') as f:
        out=list(csv.DictReader(f))
    assert out and all(None not in r and None not in r.values() for r in out)
    return out
lit=rows('082/literature')
mat=rows('082/matrix')
assert len(lit)==len({r['编号'] for r in lit})==18 and {'S','DG','GS','MJ'}<={r['编号'] for r in lit}
for r in mat:
    assert len(r)==11 and (path('082')/r['可复现证据（相对082）']).is_file()
    assert all(r.values()) and set(r['已有方法与编号'].split())<={a['编号'] for a in lit}
print('literature, claims',len(lit),len(mat))
old=rows('075/rows')
groups=collections.defaultdict(dict)
for r in old:
    d=groups[r['ref'],r['k']]
    b=int(r['b'])
    assert b not in d
    d[b]=(F(r['optimal']), 'S' if F(r['gap'])>0 else 'U')
assert len(groups)==1884 and len(old)==7536
pairs=rows('087/switches')
assert len(set((r['ref'],r['k'],r['b']) for r in pairs))==len(pairs)==5652
changes=collections.Counter()
for r in pairs:
    d=groups[r['ref'],r['k']]
    b=int(r['b'])
    delta=d[b+1][0]-d[b][0]
    assert delta==F(r['change']) and r['pattern']==''.join(d[j][1] for j in range(4))
    assert int(r['switched'])==int(d[b+1][1]!=d[b][1])
    changes[(delta>0)-(delta<0)]+=1
print('patterns',collections.Counter(''.join(d[j][1] for j in range(4)) for d in groups.values()), 'risk',changes)
for domain in ('visual','audio'):
    name='093/'+domain
    s=json.loads(path(name+'-summary.json').read_text(encoding='utf8'))
    data=rows(name+'-rows')
    def key(r): return (r['rank'],r['k'],r['b'])
    assert len(data)==len(set(map(key,data)))==s['conditions']==8*s['D']
    assert all({(int(r['k']),int(r['b'])) for r in data if r['rank']==i}=={(k,b) for k in (5,6) for b in range(4)} for i in {r['rank'] for r in data})
    multi=[r for r in data if int(r['m'])>1]
    assert len(multi)==s['multiple'] and len({r['rank'] for r in multi})==s['unique_multiple']
    assert sum(F(r['R_uniform'])>F(r['R_opt'])+F('1e-8') for r in data)==s['strict']
    for end in ('0','25'):
        assert sum(F(r['best_gain'+end])>F('1e-8') for r in data)==s['V'+end]
    eta=rows(name+'-eta10')
    assert len(eta)==len(multi) and set(map(key,eta))==set(map(key,multi))
    winners=[r for r in eta if F(r['optimal_hidden'])+F('1e-8')<F(r['best_public'])]
    pos=[r for r in multi if F(r['uniform_regret_min'])>0]
    print(domain,len(data),len(multi),s['unique_multiple'],'hidden wins(rows,units)',len(winners),len({r['rank'] for r in winners}),'positive lower(rows,units)',len(pos),len({r['rank'] for r in pos}))
cost=rows('091/cost')
extra=[r for r in cost if F(r['allow_no_query'])>F(r['forced'])+F('1e-8')]
print('optional > forced',len(extra),'of',len(cost),'largest',max(extra,key=lambda r:F(r['allow_no_query'])-F(r['forced']),default=None))
print('PASS')
