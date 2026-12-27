"""Audit the complete four-query space without changing any historical model."""
import csv,hashlib,itertools,json,gzip,time,sys,math
from collections import Counter
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy.special import expit
H=Path(__file__).resolve().parent
R=H.parent.parent
F=R/'QARC-NEXT-036'
U=R/'QARC-NEXT-037'
S=25*2**40
eps=S//10
if not __debug__:raise RuntimeError('assertions required')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def scores(x):return np.rint(x*2**40).astype('int64')*25
def paths(n,edges):
    # BFS, unit edge lengths. A direct link has distance one.
    out=[]
    for i in range(n):
        d={i:0};q=[i]
        for a in q:
            for u,b in edges:
                if u==a and b not in d:
                    d[b]=d[a]+1;q.append(b)
                    out.append((i,b,d[b]))
    return out
@lru_cache(maxsize=5)
def choices(n):
    t=np.array(list(itertools.combinations(range(n),4)),np.int16)
    bits=[int.from_bytes(np.packbits((t==j).any(1),bitorder='little').tobytes(),'little') for j in range(n)]
    return t,bits,(1<<len(t))-1
def query_space(n,pos,tau):
    # Bits are 4-subsets, not independent recordings. Each constraint contributes
    # an endpoint set; no single queried endpoint can hit them all iff alert.
    t,bits,allq=choices(n)
    if any(x>2*tau for _,_,x in pos):return None
    blocked=[(i,j,(bits[i]|bits[j]) if x>tau else (bits[i]&bits[j])) for i,j,x in pos]
    some=0
    for _,_,v in blocked:some|=v
    alert=some
    for i in {k for a,b,_ in blocked for k in (a,b)}:
        remaining=0
        for a,b,v in blocked:
            if i!=a and i!=b:remaining|=v
        alert &= ((allq^bits[i])|remaining)
    return some,alert
def raw(s,edges,t,q):
    # independent forward closure, no paths
    n=len(q);ix=np.arange(n)[:,None]
    l=np.tile(np.maximum(s-t,0),(n,1));u=np.tile(np.minimum(s+t,S),(n,1))
    l[ix,q]=u[ix,q]=s[q]
    def ok(a,b):
        for _ in range(len(s)):
            changed=False
            for i,j in edges:
                x=b[:,i]+eps
                if (b[:,j]>x).any():b[:,j]=np.minimum(b[:,j],x);changed=True
            if not changed:break
        return (a<=b).all(1)
    zero=ok(l,u.copy())
    feasible=np.zeros(n,bool)
    for v in q.T:
        a,b=l.copy(),u.copy()
        a[np.arange(n),v]=0
        b[np.arange(n),v]=S
        feasible|=ok(a,b)
    return ~zero,~feasible
def index_of(x):
    n,q=x
    r=0;lo=0
    for j,v in enumerate(sorted(q)):
        for w in range(lo,v):r+=math.comb(n-1-w,3-j)
        lo=v+1
    return r
def test(model,s,edges,names,reference,tau):
    t=round(S*tau)
    n=s.shape[1]
    P=paths(n,edges)
    combos,_,_=choices(n)
    is_u=model=='SONYC'
    rain={j for j,a in enumerate(names) if a in ['Rain','Raindrop']}
    paths_nr=paths(n,[e for e in edges if not set(e)&rain])
    counts=Counter()
    records=[]
    for j,z in enumerate(s):
        q=np.argsort(-z,kind='stable')[:4]
        positive=[(a,b,int(z[b]-z[a]-eps*d)) for a,b,d in P if z[b]-z[a]>eps*d]
        nr=[(a,b,int(z[b]-z[a]-eps*d)) for a,b,d in paths_nr if z[b]-z[a]>eps*d]
        out=query_space(n,positive,t)
        removal=query_space(n,nr,t)
        row=dict(model=model,row=j,tau=tau,positive=len(positive),max_gap=max([x for a,b,x in positive]+[0])/S,top4=q.tolist(),eligible=out is not None)
        counts['any_positive']+=bool(positive)
        counts['at_least_two']+=len(positive)>=2
        if out is not None:
            counts['D']+=1
            m,k=out
            counts['any_possible_alert']+=bool(k)
            counts['trigger_bundles']+=k.bit_count()
            counts['need_bundles']+=m.bit_count()
            pos=index_of((n,q))
            assert np.array_equal(combos[pos],np.sort(q))
            row.update(top_need=(m>>pos)&1,top_event=(k>>pos)&1,need=m.bit_count(),event=k.bit_count())
            counts['K']+=row['top_event']
            counts['top_needs_any_edit']+=row['top_need']
            if is_u and positive:
                a,b=raw(z,edges,t,combos)
                for v,w in [(a,m),(b,k)]:
                    assert int.from_bytes(np.packbits(v,bitorder='little').tobytes(),'little')==w
            elif positive:
                proposed=[pos]
                if k:proposed.append((k&-k).bit_length()-1)
                a,b=raw(z,edges,t,combos[proposed])
                assert all(a[i]==((m>>v)&1) and b[i]==((k>>v)&1) for i,v in enumerate(proposed))
            if k:
                row['first_trigger']=list(map(int,combos[(k&-k).bit_length()-1]))
                row['paths']=[[names[i],names[w],x/S] for i,w,x in positive]
            if removal is not None:
                assert not (removal[1] & ~k)
                counts['after_drop_rain_same_D']+=removal[1].bit_count()
                counts['K_after_drop_rain_same_D']+=(removal[1]>>pos)&1
        if removal is not None:
            counts['D_after_drop']+=1
            counts['all_triggers_after_drop']+=removal[1].bit_count()
        records.append(row)
    assert [counts['D'],counts['K']]==reference
    result=dict(model=model,tau=tau,N=len(s),nodes=n,edges=len(edges),max_depth=max(w for _,_,w in P),
        Q_per_clip=len(combos),**counts)
    return result,records

def main():
    t=time.perf_counter()
    audit=[];totals=[]
    u=json.loads((U/'cohort.json').read_bytes())
    a=u['axis'];e=[(a.index(x),a.index(y)) for x,y in u['edges']]
    SON=scores(np.clip(np.load(U/'raw_validation_scores.npy'),0,1))
    for r in csv.DictReader((U/'conditions.csv').open()):
        row,rows=test('SONYC',SON,e,[u['names'][x] for x in a],[int(r['D']),int(r['K'])],float(r['tau']))
        totals.append(row);audit+=rows
    f=json.loads((F/'axis.json').read_bytes())
    a=f['mids'];e=[(a.index(x),a.index(y)) for x,y in f['edges']]
    with np.load(F/'logits.npz') as npz:
        for r in csv.DictReader((F/'conditions.csv').open()):
            if r['group']!='all' or r['query']!='top4':continue
            z=npz[r['model']].astype(float)
            x=(z[100:]-z[:100].mean())/z[:100].std() if r['map']=='fit' else z[100:]
            row,rows=test(r['model']+'_'+r['map'],scores(expit(x)),e,f['names'],[int(r['D']),int(r['K'])],float(r['tau']))
            totals.append(row);audit+=rows
    assert len(totals)==15
    sources=[U/'cohort.json',U/'raw_validation_scores.npy',U/'conditions.csv',F/'axis.json',F/'logits.npz',F/'conditions.csv',H/'space.py']
    hashes={str(p.relative_to(R).as_posix()):sha(p) for p in sources}
    if '--check' in sys.argv:
        assert json.loads((H/'space.json').read_bytes())==dict(inputs=hashes,cells=totals)
        with gzip.open(H/'space.jsonl.gz') as f:assert list(map(json.loads,f))==audit
    else:
        (H/'space.json').write_text(json.dumps(dict(inputs=hashes,cells=totals),indent=1)+'\n',encoding='utf8')
        with gzip.GzipFile(str(H/'space.jsonl.gz'),'wb',mtime=0) as f:
            for row in audit:f.write((json.dumps(row,separators=(',',':'))+'\n').encode())
        with (H/'space.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,list(totals[0]));w.writeheader();w.writerows(totals)
    print('PASS 15 cells,',len(audit),'record-conditions. seconds',time.perf_counter()-t)
if __name__=='__main__':main()
