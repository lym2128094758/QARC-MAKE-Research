"""Alternative fixed-charge cover frontier. No truth and no solver imports."""
from pathlib import Path
from graphlib import TopologicalSorter
from itertools import combinations
from collections import Counter,defaultdict
import hashlib,sys,json,gzip,csv,io
H=Path(__file__).resolve().parent
R=H.parent
S=25*2**40
if not __debug__:raise RuntimeError('assertions required')
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def paths(n,edges):
    parents=[[] for _ in range(n)]
    for u,v in edges:parents[v].append(u)
    d=[{} for _ in range(n)]
    for v in TopologicalSorter(dict(enumerate(parents))).static_order():
        for u in parents[v]:
            d[v][u]=1
            for a,t in d[u].items():d[v][a]=min(t+1,d[v].get(a,t+1))
    return [(u,v,t) for v,row in enumerate(d) for u,t in row.items()]
def family(s,q,edges,tau=S//5,eps=S//10):
    # edges here are paths represented by hop count, constant edge tolerance
    ix={v:1<<i for i,v in enumerate(q)}
    assert len(ix)==len(q)
    n=len(q);mandatory=0;pos=set();strong=set()
    for a,b,t in edges:
        g=s[b]-s[a]-eps*t
        if g<=0:continue
        if g>2*tau:raise ValueError('all-background feasibility is required')
        u,v=ix.get(a,0),ix.get(b,0)
        if u and v:
            pos.add(u|v)
            if g>tau:strong.add(u|v)
        elif g>tau:mandatory|=u|v
    covers={}
    for C in range(1<<n):
        if mandatory&~C or any(not C&e for e in pos):continue
        forced=0
        for e in strong:
            if e&~C:forced|=e&C
        covers[C]=forced
    c=min(map(int.bit_count,covers))
    simple=all(not e&~mandatory for e in strong)
    certificate=all(not f for C,f in covers.items() if C.bit_count()==c)
    assert not simple or certificate
    result=[];frontier=[]
    for b in range(n+1):
        m=min(C.bit_count() for C,f in covers.items() if f.bit_count()<=b)
        frontier.append(m)
        opt=set()
        for C,f in covers.items():
            if C.bit_count()!=m or f.bit_count()>b:continue
            for r in combinations([1<<i for i in range(n) if (C&~f)>>i&1],max(0,m-b)):
                opt.add(sum(r))
        assert opt and all(r.bit_count()==max(0,m-b) for r in opt)
        result.append(opt)
    exact=True
    for z,nxt in zip(result,result[1:]):
        if z=={0}:assert nxt=={0};continue
        shadow={r^(1<<i) for r in z for i in range(n) if r>>i&1}
        if shadow!=nxt:exact=False
    assert not certificate or exact
    return result,frontier,simple,certificate,exact,len(strong),mandatory
def run():
    table=defaultdict(Counter);records=[];used={}
    for source in ('045','050'):
        p=R/('QARC-NEXT-'+source)
        for filename in ['graphs.json','contracts.gz','decisions.gz']:
            used[source+'/'+filename]=digest(p/filename)
        graph=json.loads((p/'graphs.json').read_bytes())
        P={k:paths(len(ax),edges) for k,(ax,edges) in graph.items()}
        rows=iter(map(json.loads,gzip.open(p/'decisions.gz')))
        for idx,row in enumerate(map(json.loads,gzip.open(p/'contracts.gz'))):
            fam,m,simple,cert,exact,strong,Hmask=family(row['s'],row['q'],P[row['axis']])
            for b in (0,1):
                ref=next(rows)
                assert ref['key']==row['key'] and ref['q']==row['q'] and ref['b']==b
                assert fam[b]==set(ref['opt'])
            group=row['group'];name=(source,group)
            items=dict(n=1,only_externals=int(m[0]==Hmask.bit_count()),single_plus=int(m[0]>Hmask.bit_count() and len(fam[0])==1),base_multiple=int(len(fam[0])>1),external_forcing=int(bool(Hmask)),internal_strong=int(bool(strong)),
                simple=int(simple),certificate=int(cert),all_b_shadow=int(exact),strict_drop=int(m[0]>m[1]),
                shadow_excess=int(m[1]==m[0] and {r^(1<<j) for r in fam[0] for j in range(len(row['q'])) if r>>j&1}!=fam[1]))
            table[name].update(items)
            records.append(dict(source=source,group=group,index=idx,key=row['key'],external=Hmask,m=m,
                opt=[sorted(a) for a in fam],simple=simple,cert=cert,exact=exact))
        assert next(rows,None) is None
    buf=io.StringIO(newline='')
    w=csv.DictWriter(buf,['source','group',*next(iter(table.values()))],lineterminator='\n')
    w.writeheader()
    for (source,g),c in table.items():w.writerow(dict(source=source,group=g,**c))
    text=buf.getvalue();print(text,end='')
    out=H/'frontier.json.gz'
    payload=dict(inputs=used,rows=records)
    if '--check' in sys.argv:
        assert json.load(gzip.open(out))==payload
        assert (H/'frontier.csv').read_text(encoding='utf8')==text
    else:
        with gzip.GzipFile(str(out),'wb',mtime=0) as f:f.write(json.dumps(payload,separators=(',',':')).encode())
        (H/'frontier.csv').write_bytes(text.encode())
if __name__=='__main__':run()
