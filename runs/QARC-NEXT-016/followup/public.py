"""No solver or model: reconstruct losses by exhaustive enumeration of disconnected blocks."""
import csv, gzip, json, hashlib, sys
from collections import Counter, defaultdict
from decimal import Decimal
from itertools import product
from pathlib import Path
H = Path(__file__).resolve().parent
E = H.parent/'evidence'
S = 25 * 2**40
if not __debug__:
    raise RuntimeError('Do not disable assertions')

def table(name, root=H):
    with (root/(name+'.csv')).open(encoding='utf8') as f:
        return list(csv.DictReader(f))

def rows(name, root=H):
    with gzip.open(root/(name+'.jsonl.gz'), 'rt', encoding='utf8') as f:
        yield from map(json.loads, f)

def read(name, root=H):
    return json.loads((root/(name+'.json')).read_text(encoding='utf8'))

if '--hash' in sys.argv:
    for root in [H.parent, H]:
        lines = (root/'SHA256SUMS').read_text(encoding='utf8').splitlines()
        for line in lines:
            digest, path = line.split('  ', 1)
            assert hashlib.sha256((root/path).read_bytes()).hexdigest() == digest, path
        print('hash OK', root.name, len(lines))

cells = table('radius')
counts = defaultdict(Counter)
seen = set()
for c,u,m,i,p,r,a,q in rows('radius'):
    rec = cells[c]
    t,b = (int(Decimal(rec[x])*S) for x in ('tau','radius'))
    assert (c,u) not in seen and len(set(q)) == len(q) == 4 and 0 <= i <= m <= S
    seen.add((c,u))
    assert (a is None) == (rec['query'] != 'archive-own')
    assert (a is None or a == p) and p == r == int(m <= 2*t and i <= t+b)
    counts[c].update(N=1, background=int(m<=2*t), eligible=p, threshold_wrong=int(m<=2*t)-p)
for c,rec in enumerate(cells):
    assert c == int(rec['cell']) and counts[c] and all(int(rec[k]) == v for k,v in counts[c].items())
    assert int(rec['mismatch_edge']) == int(rec['mismatch_archive'] or 0) == 0
print('radius records', len(seen), 'false inclusions',sum(v['threshold_wrong'] for v in counts.values()))
del seen

conf = table('confusion',E)
opt = table('optima')
domain = {int(r['scope'][5:]):r['graph'] for r in opt if r['scope'].startswith('cell-')}
axis = read('axes',E)
options = {}
for g,edges in read('edges-by-axis',E).items():
    inc = defaultdict(list)
    for a,b in edges:
        inc[b].append(a)
    options[g] = {b:sorted(z,key=axis[g].__getitem__) for b,z in inc.items()}
members = {(c,u):(q,d,k) for c,u,q,d,_,_,k,*_ in rows('members',E) if c in domain}
assert len(members) == len(domain)*3000

def assignments(b,opts):
    for v in product(*(opts[j] for j in b)):
        yield dict(zip(b,v))

def survives(key,x):
    q,paths = factors[key]
    left = set(q)
    for p in paths:
        if all(x.get(b,a)==a for a,b in zip(p,p[1:])):
            left.intersection_update((p[0],p[-1]))
    return not left

# Derive dependence afresh from the archived paths. Ignore optimized truth vectors for solving.
factors = {}
support = {}
for c,u,q,paths,active,truth in rows('factors'):
    key = c,u
    assert members[key] == (q,1,1) and key not in factors
    opts = options[domain[c]]
    t,e = int(conf[c]['tau_grid']),int(conf[c]['epsilon_grid'])
    for p,l,h in paths:
        assert 0 <= l < h <= S and all(a in opts[b] for a,b in zip(p,p[1:]))
        assert h-l > (len(p)-1)*e + t*((p[0] not in q)+(p[-1] not in q))
    factors[key] = q,[p for p,_,_ in paths]
    nodes = {b for p,_,_ in paths for b in p[1:] if len(opts[b])>1}
    assert set(active) <= nodes
    for x in assignments(sorted(nodes),opts):
        i = 0
        for b in active:
            i = i*len(opts[b])+opts[b].index(x[b])
        assert truth[i] == survives(key,x)
    support[key] = set(active)
assert set(factors) == {k for k,(_,_,v) in members.items() if v}
parents = read('parents')
dedup = {r['graph']:r for r in rows('dedup')}
targets = {}
def brute(keys,g):
    opts = options[g]
    blocks = []
    for k in keys:
        block = support[k].copy()
        if not block:
            continue
        for other in blocks.copy():
            if block & other:
                block.update(other)
                blocks.remove(other)
        blocks.append(block)
    val = sum(not support[k] for k in keys)
    default = {b:l[0] for b,l in opts.items() if len(l)>1}
    peak = 0
    for block in blocks:
        arr = [k for k in keys if block & support[k]]
        scores = [sum(survives(k,default|x) for k in arr) for x in assignments(sorted(block),opts)]
        peak = max(peak,len(scores))
        val += max(scores)
    return val,peak

for rec in opt + [dict(graph=g,scope='dedup') for g in dedup]:
    g,mode = rec['graph'],rec['scope']
    keys = sorted(k for k in factors if domain[k[0]] == g and
        (k[0] == int(mode[5:]) if mode.startswith('cell-') else mode=='plus-native' or conf[k[0]]['source']=='010'))
    if mode=='dedup':
        uni = {}
        for c,u in keys:
            r = conf[c]
            uni.setdefault((u,r['model'],r['recipe'],r['tau'],tuple(sorted(factors[c,u][0]))),(c,u))
        keys = list(uni.values())
        z = dedup[g]
        assert keys == list(map(tuple,z['keys'])) and len(keys)==z['n']
        choice,n,loss = z['chosen'],z['max_retained'],z['loss']
    else:
        choice,n,loss = parents[g+'-'+mode],int(rec['max_preserved']),int(rec['min_loss'])
        assert n==int(rec['ip_preserved']) and len(keys)==int(rec['K'])
    x = {int(b):a for b,a in choice.items()}
    assert set(x)=={b for b,l in options[g].items() if len(l)>1} and all(a in options[g][b] for b,a in x.items())
    best,peak = brute(keys,g)
    assert best==n==sum(survives(key,x) for key in keys) and len(keys)-n==loss
    targets[g,mode] = set(keys),loss
    if not mode.startswith('cell-'):
        print(g,mode,len(keys),best,loss,'max assignments per block',peak)

used = defaultdict(set)
for g,mode,b,a,z,k,j,v,w in rows('pair-witnesses'):
    tag = g,mode
    assert a!=z
    for key,parent,edit in [(tuple(k),a,v),(tuple(j),z,w)]:
        assert key in targets[tag][0] and key not in used[tag]
        used[tag].add(key)
        q,paths = factors[key]
        assert edit in q and parent in options[g][b]
        assert all((parent,b) in zip(p,p[1:]) for p in paths if edit not in (p[0],p[-1]))
bounds = table('pair-bounds')
assert len(bounds)==len(targets)
for r in bounds:
    tag = r['graph'],r['scope']
    assert len(used[tag])==2*int(r['disjoint_pairs'])
    assert int(r['gap'])+int(r['disjoint_pairs'])==int(r['loss'])==targets[tag][1]

switch = {}
for c,u,label,d,k,nd,nk in rows('forest-switches'):
    assert members[c,u][1:]==(d,k) and (nd,nk)!=(d,k) and nd>=d and nk<=nd and (not d or nk<=k)
    assert (c,u,label) not in switch
    switch[c,u,label] = nd,nk
bycell = defaultdict(list)
for c,u in members:
    bycell[c].append(u)
total = len(switch)
for r in table('forests'):
    c,g,label = int(r['cell']),r['graph'],r['forest']
    x = ({b:l[0 if label=='first' else -1] for b,l in options[g].items()} if label in ('first','last')
         else {int(b):a for b,a in parents[g+'-'+label[4:]].items()})
    stat = Counter()
    for u in bycell[c]:
        _,d,k = members[c,u]
        nd,nk = switch.pop((c,u,label),(d,k))
        if k:
            assert survives((c,u),x)==nk
        stat.update(N=1,D=d,K=k,after_D=nd,after_K=nk,retained=k*nk,lost=k*(1-nk),new_D=nd-d,new_K=nk*(1-d))
    assert all(int(r[k])==v for k,v in stat.items())
assert not switch
print('OK: exact optima',len(targets),'path records',len(factors),'pair certificates',sum(map(len,used.values()))//2,'transitions',total)
