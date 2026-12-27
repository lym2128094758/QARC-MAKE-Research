"""Read original PWN tables and manual annotations only. No WSD tags enter the features."""
from fetch import *
import tarfile,re,xml.etree.ElementTree as ET,math,collections as co,graphlib,sys,csv
from itertools import chain
from functools import lru_cache
if not __debug__:raise RuntimeError('assertions required')
def digest(s):return hashlib.sha256(s.encode()).hexdigest()
def parse():
    pins=json.loads((H/'sources.json').read_bytes())
    db,gloss=[A/t['url'].split('/')[-1] for t in pins]
    assert [sha(db),sha(gloss)]==[x['sha'] for x in pins]
    parents={};keys={}
    with tarfile.open(db) as f:
        for line in f.extractfile('dict/data.noun'):
            if line.startswith(b' '):continue
            words=line.decode().split('|')[0].split();off=words[0];i=4+2*int(words[3],16)
            parents[off]=sorted({words[j+1] for j in range(i+1,i+1+int(words[i])*4,4) if words[j]=='@' and words[j+2:j+4]==['n','0000']})
        for line in f.extractfile('dict/index.sense'):
            k,v,*_=line.decode().split()
            if '%1:' in k:keys[k]=v
    assert all(u in parents for row in parents.values() for u in row)
    source=0;items=[];unknown=0
    with tarfile.open(gloss,'r|bz2') as tar:
        part=next(x for x in tar if x.name=='WordNet-3.0/glosstag/merged/noun.xml')
        for _,r in ET.iterparse(tar.extractfile(part)):
            if r.tag!='synset':continue
            source+=1
            txt=r.findtext('./gloss[@desc="orig"]/orig') or ''
            words=frozenset(re.findall('[a-z]+',txt.lower()))
            tags={m.get('sk','') for z in r.iter() if z.get('tag')=='man' for m in z.findall('id') if '%1:' in m.get('sk','')}
            label={keys[k] for k in tags if k in keys}
            unknown+=sum(k not in keys for k in tags)
            if label and len(words)>=4:items.append((r.get('ofs'),words,sorted(label)))
            r.clear()
    print('parsed',source,len(items),'unmapped manual terms',unknown,flush=True)
    return parents,items,source,unknown
def dedup(items):
    # Prefix filtering for exact joins: if J>=.85 there are at least ceil(.85*n)
    # shared words on each side. The earliest common word lies in both prefixes.
    counts=co.Counter(w for _,words,_ in items for w in words)
    buckets=co.defaultdict(list)
    ids=list(range(len(items)))
    def root(i):
        while i!=ids[i]:
            ids[i]=ids[ids[i]];i=ids[i]
        return i
    pairs=0
    for i,(_,words,_) in enumerate(items):
        m=len(words);prefix=sorted(words,key=lambda w:(counts[w],w))[:1+m-(85*m+99)//100]
        for j in {j for w in prefix for j in buckets[w]}:
            other=items[j][1];n=len(other)
            if min(m,n)*100<85*max(m,n):continue
            if len(words&other)*100>=85*len(words|other):
                x,y=root(i),root(j);ids[max(x,y)]=min(x,y);pairs+=1
        for w in prefix:buckets[w].append(i)
    unique=[item for i,item in enumerate(items) if root(i)==i]
    return sorted(unique,key=lambda r:digest('QARC019|'+r[0])),pairs
def stats(axis,E):
    n=len(axis);par=[[] for v in axis];cc=list(range(n));depth=[0]*n;leaves=set(range(n));down=[set() for v in axis]
    def root(a):
        while a!=cc[a]:a=cc[a]
        return a
    for a,b in E:
        par[b].append(a);cc[root(a)]=root(b);depth[b]=max(depth[b],depth[a]+1);leaves.discard(a)
    for a,b in reversed(E):down[a]|=down[b]|{b}
    multi=sum(len(q)>1 for q in par)
    return dict(nodes=n,edges=len(E),max_depth=max(depth),mean_depth=sum(depth)/n,max_indegree=max(map(len,par)),multi=multi,multi_fraction=multi/n,weak_components=len({root(i) for i in range(n)}),roots=par.count([]),leaves=len(leaves),directed_density=len(E)/(n*(n-1)),reachable=sum(map(len,down)))
def make():
    par,items,n,missing=parse()
    raw_n=len(items)
    items,pairs=dedup(items)
    unique=len(items);items=items[:41250]
    assert len(items)>2000
    print('dedup',unique,pairs,flush=True)
    @lru_cache(None)
    def up(k):
        return {k}.union(*(up(u) for u in par[k]))
    labels=[set().union(*(up(k) for k in tags)) for _,_,tags in items]
    count=co.Counter(k for row in labels[1250:] for k in row)
    ranked=sorted(count,key=lambda k:(-count[k],k))
    extra=[k for k in ranked if count[k]>=10 and len(par[k])>=2][:48]
    axis=sorted(set(ranked[:384]+extra+list(chain.from_iterable(par[k] for k in extra))))
    idx={k:i for i,k in enumerate(axis)}
    inc={i:[idx[u] for u in par[k] if u in idx] for i,k in enumerate(axis)}
    order=tuple(graphlib.TopologicalSorter(inc).static_order())
    E=[(u,b) for b in order for u in inc[b]]
    graph=stats(axis,E)
    assert graph['multi']>0
    print(graph,flush=True)
    sets=[(0,250),(250,1250),(1250,len(items))]
    doc=dict(raw_synsets=n,eligible=raw_n,unknown_manual_keys=missing,duplicates_edges=pairs,unique=unique,axis=axis,edges=E,graph=graph,priority_multi=len(extra),count=[count[k] for k in axis])
    data=[[digest('id|'+key)[:20],sorted(words),sorted(idx[k] for k in row if k in idx)] for (key,words,tags),row in zip(items,labels)]
    assert len(set(r[0] for r in data))==len(data)
    doc['splits']={split:dict(n=b-a,labels_present=sum(bool(y) for _,_,y in data[a:b]),ordered_ids_sha=digest(' '.join(d[0] for d in data[a:b]))) for (a,b),split in zip(sets,['fit','analysis','train'])}
    save(A/'gloss-local.json',data)
    doc['prepared_sha']=sha(A/'gloss-local.json')
    if (H/'graph.json').exists():assert json.loads((H/'graph.json').read_bytes())==json.loads(json.dumps(doc))
    else:save(H/'graph.json',doc)
    print(doc['splits'],flush=True)
if __name__=='__main__':make()
