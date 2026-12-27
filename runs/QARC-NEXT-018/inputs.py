"""Independent score alignment, query selection and direct-edge feasibility. No historical solver imports."""
from pathlib import Path
from hashlib import sha256
from collections import defaultdict
from functools import lru_cache
from graphlib import TopologicalSorter
import json,csv,gzip,os,time,sys,itertools
import numpy as np
from scipy.special import expit
H=Path(__file__).resolve().parent
R=H.parent
O=H/'evidence'
A=Path(os.environ.get('QARC_ASSETS','E:/QARC-Research-Assets'))
S=25*2**40
EPS=S//10
T=(S*3//20,S//5,S*3//10)
if not __debug__:raise RuntimeError('assertions required')
def ev(n):return R/('QARC-NEXT-'+n)/'evidence'
def read(p):return json.loads(p.read_bytes())
def save(name,x):
    (O/name).write_bytes((json.dumps(x,ensure_ascii=False,indent=1)+'\n').encode())
def pack(x):return json.dumps(x,separators=(',',':'),ensure_ascii=False).encode()
def gz(name,rows):
    with gzip.GzipFile(str(O/name),'wb',mtime=0) as f:
        for x in rows:f.write(pack(x)+b'\n')
def lines(p):
    with gzip.open(p,'rb') as f:yield from map(json.loads,f)
def sha(p):
    with open(p,'rb') as f:return __import__('hashlib').file_digest(f,'sha256').hexdigest()
def fp(x):return sha256(pack(sorted(x))).hexdigest()
def token(ds,x):return sha256(('QARC-LONG-001:'+('COCO' if ds=='coco' else 'OI')+':'+str(x)).encode()).hexdigest()[:20]
def local(path):
    p=A/path
    assert sha(p)==read(ev('016').parent/'inputs.json')['assets_sha256'][path]
    return p
def meta(ds,m):
    return next(x for x in read(ev('010')/'visual-run-index.json')['runs'] if x['dataset']==ds and x['model']==m)
def design():
    # Only condition descriptors, never counts or predicted outcomes.
    with (ev('016')/'confusion.csv').open(encoding='utf8') as f:
        for r in csv.DictReader(f):
            native=(r['source'],r['dataset'],r['model'],r['recipe'],r['query'])==('LONG','OI','siglip','native','fixed')
            if r['source']=='010' or native:
                yield int(r['cell']),('common' if native else r['dataset']),('native' if native else r['model']),('fixed_vit' if native else r['query']),int(r['design_k']),['0.15','0.2','0.3'].index(r['tau']),int(r['actual_k'])
@lru_cache(None)
def graph(ds):
    if ds=='coco':
        doc=read(ev('007B')/'graph.json')
        axis=[r['id'] for r in doc['nodes']]
        links={(e['parent'],e['child']) for e in doc['edges']}
    else:
        raw=read(local('public-rebuild-v1/papers/bbox_labels_600_hierarchy.json'))
        axis=(ev('002')/'mid-order.txt').read_text(encoding='utf8').splitlines()
        if ds=='common':axis=sorted(set(axis)-set(read(ev('009')/'supervised-assets.json')['missing_mids']))
        def descend(n):
            for child in n.get('Subcategory',[]):
                yield n['LabelName'],child['LabelName']
                yield from descend(child)
        links=set(descend(raw))
    idx={m:i for i,m in enumerate(axis)}
    edges=sorted((idx[a],idx[b]) for a,b in links if a in idx and b in idx)
    n=len(axis)
    assert (n,len(edges))=={'common':(545,491),'old601':(601,557),'coco':(174,101)}[ds]
    inc={i:[] for i in range(n)}
    for a,b in edges:inc[b].append(a)
    order=list(TopologicalSorter(inc).static_order())
    rank={v:i for i,v in enumerate(order)}
    edges.sort(key=lambda e:(rank[e[1]],e[0]))
    return axis,edges
@lru_cache(None)
def scores(ds,m):
    axis,edges=graph(ds)
    ix=meta(ds,'siglip' if m=='native' else m)['calibration']
    src={'vit':'public-rebuild-v1/predictions/vit-full','siglip':'QARC-NEXT-003/siglip-full',
        'native':'QARC-NEXT-003/siglip-full','oidv2':'QARC-NEXT-010/resnet-old'}.get(m)
    if ds=='coco':src='QARC-NEXT-010/coco-siglip-analysis' if m=='siglip' else 'QARC-NEXT-007B/'+m+'-analysis'
    with np.load(local(src+'/scores.npz'),allow_pickle=False) as z:
        ids=z['ids'].tolist()
        lookup={v:j for j,v in enumerate(z['mids'].tolist())}
        cols=[lookup[x] for x in axis]
        assert len(set(ids))==len(ids) and len(set(cols))==len(axis)
        if ds=='old601':p=z['scores'][:,cols].astype(float)
        elif ds=='coco':p=expit((z['cos'][:,cols].astype(float)-ix['fit_mu'])/ix['fit_sd'])
        else:
            x=z['logits'][:,cols].astype(float)
            if m=='native':p=expit(x)
            else:
                p=np.empty_like(x)
                folds=np.array([ix['folds'][i] for i in ids])
                for f,c in enumerate(ix['calibration']):
                    assert c['fold']==f and c['sigma']>0
                    p[folds==f]=expit((x[folds==f]-c['mu'])/c['sigma'])
                assert set(folds)==set(range(5))
        fixed=z['cos'][:,cols] if ds=='common' and m=='vit' else None
    assert np.isfinite(p).all() and 0<=p.min()<=p.max()<=1
    return ids,np.rint(p*2**40).astype(np.int64)*25,fixed
@lru_cache(None)
def queries(ds,m):
    ids,s,_=scores(ds,m)
    axis,edges=graph(ds)
    n=len(axis)
    # Reachability only for defining structural query families, not for evaluating feasibility.
    up=[set() for _ in axis];down=[set() for _ in axis]
    for a,b in edges:up[b]|={a}|up[a]
    for a,b in reversed(edges):down[a]|={b}|down[b]
    comparable=[x|y for x,y in zip(up,down)]
    groups=[[list(t) for t in w if len(t)>=4] for w in (down,up)]
    lex=np.argsort(np.argsort(axis))
    order=np.lexsort((np.broadcast_to(lex,s.shape),-s),axis=1)
    out=defaultdict(list)
    if ds=='common':
        vi,_,fixed=scores('common','vit')
        index={v:j for j,v in enumerate(vi)}
        out['fixed_vit',4]=np.lexsort((np.broadcast_to(lex,fixed.shape),-fixed),axis=1)[[index[i] for i in ids],:4].tolist()
    needed={(f,k) for _,d,mo,f,k,_,_ in design() if d==ds and mo==m}
    for j,i in enumerate(ids):
        seq=order[j].tolist()
        for f,k in sorted(needed):
            if f=='fixed_vit':continue
            if f=='top':q=seq[:k]
            elif f=='threshold':q=[v for v in seq[:8] if s[j,v]>=S//2]
            elif f=='random':
                seed=int.from_bytes(sha256(f'20261226:{i}:4'.encode()).digest()[:8],'big')
                chosen=set(np.random.default_rng(seed).choice(n,4,replace=False))
                q=[v for v in seq if v in chosen]
            elif f=='antichain':
                q=[]
                for v in seq:
                    if not comparable[v].intersection(q):q.append(v)
                    if len(q)==4:break
                assert len(q)==4
            else:
                rank={v:a for a,v in enumerate(seq)}
                group=groups[['shared_ancestor','shared_descendant'].index(f)]
                q=[seq[a] for a in min((sorted(rank[x] for x in vs)[:4] for vs in group),default=[])]
            out[f,k].append(q)
    return out
def replay(s,q,t,edges,one):
    # Topological envelope evaluated over raw edges. Every distinct query release is checked.
    ix=np.arange(len(s))
    yes=np.full(len(s),not one)
    for col in q.T:
        lo=np.maximum(0,s-t); hi=np.minimum(S,s+t)
        if one:
            lo[ix[:,None],q]=hi[ix[:,None],q]=s[ix[:,None],q]
        lo[ix,col]=0;hi[ix,col]=S
        for a,b in edges:hi[:,b]=np.minimum(hi[:,b],hi[:,a]+EPS)
        ok=(lo<=hi).all(axis=1)
        if one:yes|=ok
        else:yes&=ok
    return yes
@lru_cache(None)
def historical(ds,m):
    # Used only to compare fingerprints after prediction. No edits/forest/path input.
    rec=meta(ds,m)
    path=ev('010')/rec['raw']
    assert sha(path)==rec['raw_sha256']
    seen=defaultdict(list)
    for row in lines(path):
        if row['status']!='evaluated' or row.get('boundary'): continue
        d=all(x in (0,1) for x in row['single'])
        k=d and (row['joint'] is None or row['joint']>1)
        seen[row['f'],row['k'],row['t'],len(row['q'])].append([token(ds,row['id']),row['q'],int(d),int(k)])
    return {k:fp(v) for k,v in seen.items()}
def rebuild(ds,subset=None,native=False):
    events=[]; audit=[]
    axis,edges=graph(ds)
    for c,d,m,f,k,ti,n in design():
        if ds!=d or (subset is not None and c not in subset) or (m=='native')!=native:continue
        ids,s,_=scores(d,m)
        seq=queries(d,m)[f,k]
        indices=[i for i,v in enumerate(seq) if len(v)==n]
        q=np.array([seq[i] for i in indices])
        assert n and len(q) and (np.diff(np.sort(q,axis=1),axis=1)>0).all()
        t=T[ti]
        result=[]
        for b in range(0,len(q),256):
            jj=indices[b:b+256]; x=s[jj]; y=q[b:b+256]
            good=replay(x,y,t,edges,False)
            positive=good&~replay(x,y,t,edges,True)
            for i,a,h in zip(jj,good,positive):
                u=token(d,ids[i]);result.append([u,seq[i],int(a),int(h)])
                if h:events.append((c,u,seq[i],t,s[i]))
        digest=fp(result)
        ref=historical(d,m)[f,k,ti,n] if not native else None
        if ref is not None and digest!=ref:raise ValueError(('ordered-query / D / K mismatch',c,digest,ref))
        audit.append(dict(cell=c,dataset=d,model=m,family=f,design_k=k,actual_k=n,tau_grid=t,N=len(result),
                          D=sum(x[2] for x in result),K=sum(x[3] for x in result),digest=digest,archive=ref))
    assert audit and events
    return sorted(events,key=lambda r:r[:2]),audit
