"""Compare on keys. Forward score DP, reverse raw boxes, no solver D as a prediction."""
import sys,itertools,time,platform,zipfile,collections as co
from pathlib import Path
import numpy as np
from freeze import H,R,A,check,sha
L=H.parent/'QARC-LONG-001'
sys.path[:0]=[str(L),str(H.parent/'QARC-NEXT-013')]
from io_long import read,dump,rows,table,csv_out,dump_rows,token,bound,e,SCALE,EPS
from io11 import TAU
from datasets import oi,coco,audio
from reconstruct import scores
from models import grid,arrays,slices,graph_oid
from oracle import Dag
from scipy.special import expit
from scipy import __version__ as scipy_version
from verify_public import PERMUTATIONS,decode
E=H/'evidence'
V=e(R,'010')
T=(.15,.2,.3)
LONG=L/'evidence'
ORDER=e(R,'013')/'query-order.zip'
def tops(s,axis):
    return np.lexsort((np.broadcast_to(np.argsort(np.argsort(axis)),s.shape),-s),axis=1)[:,:4]
def raw(g,s,q,t,ep,release=None):
    """Reverse lower propagation on original direct edges only. release=None frees q."""
    lo=np.maximum(0,s-t)
    hi=np.minimum(SCALE,s+t)
    ix=np.arange(len(s))[:,None],q
    if release is not None:
        lo[ix]=hi[ix]=s[ix]
        ix=ix[0],q[:,release]
    lo[ix],hi[ix]=0,SCALE
    for a,b in reversed(g.levels):
        np.maximum.at(lo,(slice(None),a),lo[:,b]-ep)
    return (hi>=lo).all(axis=1)
def singles(g,s,q,t,ep):
    return np.logical_and.reduce([raw(g,s,q[:,j:j+1],t,ep) for j in range(q.shape[1])])
def joint(g,s,q,t,ep):
    return np.logical_or.reduce([raw(g,s,q,t,ep,[j]) for j in range(q.shape[1])])
def maximum(g,s,ep):
    """Vectorized topological relaxation. Strict improvement keeps first tie."""
    z=s.copy()
    pred=np.full(s.shape,-1,np.int16)
    direct=np.zeros(len(s),dtype=np.int64)
    for aa,bb in g.levels:
        for a,b in zip(aa,bb):
            direct=np.maximum(direct,s[:,b]-s[:,a]-ep)
            better=z[:,a]+ep<z[:,b]
            z[better,b]=z[better,a]+ep
            pred[better,b]=a
    gaps=s-z
    end=gaps.argmax(1)
    mx=gaps.max(1)
    paths=[]
    for j,k in enumerate(end):
        p=[int(k)]
        while pred[j,k]>=0:
            k=pred[j,k]
            p.append(int(k))
        p=p[::-1]
        assert mx[j]==s[j,p[-1]]-s[j,p[0]]-ep*(len(p)-1)
        paths.append(p if mx[j] else [])
    return mx,direct,paths
def predict(g,s,q,t,ep,mx):
    """Every violating endpoint pair must contain every tested singleton."""
    if q.shape[1]>=3:
        return mx<=2*t
    a,b=g.path_left,g.path_right
    bad=s[:,b]-s[:,a]>(g.path_gap//EPS)*ep+2*t
    return np.logical_and.reduce([(~bad|(a==v[:,None])|(b==v[:,None])).all(1) for v in q.T])
def old(model):
    axis,links=graph_oid(R,A,False)
    path=A/('QARC-NEXT-003/siglip-full/scores.npz' if model=='siglip' else 'public-rebuild-v1/predictions/vit-full/scores.npz')
    x=arrays(path)
    ids=x['ids'].tolist()
    if model=='vit':
        p=read(e(R,'006')/'vit-parameters.json')['parameters']['standardized']
        s=grid(expit((slices(x,ids,axis,'cos').astype(float)-p['center'])/p['scale']))
    else:
        s=grid(slices(x,ids,axis,'scores'))
    return ids,axis,links,s
def load(ds,m):
    return oi(A,m) if ds=='OI' else coco(A,m) if ds=='COCO' else audio(A)
def allsets():
    for ds,models in [('OI',('vit','siglip','oidv2')),('COCO',('vit','rn50','siglip')),('FSD',('ast',))]:
        for m in models:
            yield ds,m,load(ds,m)
def first_error(msg,rec):
    f=E/'first-discrepancy.json'
    if not f.exists():
        dump(f,dict(error=msg,example=rec))
    raise ValueError(msg+' '+str(rec)[:230])
def prepared(g,s,ep):
    assert s.dtype==np.int64 and 0<=s.min()<=s.max()<=SCALE
    return maximum(g,s,ep)
def groups10(ds,m,ids):
    idx={v:i for i,v in enumerate(ids)}
    src=next(b for b in read(V/'visual-run-index.json')['runs'] if b['dataset']==ds and b['model']==m)
    cells=co.defaultdict(list)
    for r in rows(bound(V/src['raw'],src['raw_sha256'])):
        key=r['f'],r['k'],r['t']
        cells[key].append((idx[r['id']],r))
    for key,b in sorted(cells.items()):
        assert sorted(i for i,r in b)==list(range(len(ids)))
        yield key,b
def audit():
    start=time.perf_counter()
    stats=[]; excluded=[]; small=[]; bits=co.Counter(); axes={}; cells={}; prior={}; groups={}
    visual=list(table(V/'visual-cells.csv'))
    def compare(name,ds,m,recipe,f,k,tj,g,s,keys,records,ep,pre):
        tau=TAU[tj]//(EPS//ep)
        sizes=co.defaultdict(list)
        for i,q,d,k0 in records:
            sizes[len(q)].append((i,q,d,k0))
        mx,di,paths=pre
        for n,b in sorted(sizes.items()):
            i,q,ref,hits=map(np.asarray,zip(*sorted(b)))
            assert n>=1 and ((np.diff(np.sort(q),axis=1)>0).all()) and q.min()>=0 and q.max()<g.n
            assert len(set(i))==len(i)
            pred=[]; actual=[]
            for j in range(0,len(i),256):
                u=i[j:j+256]; y=q[j:j+256]
                pred.append(predict(g,s[u],y,tau,ep,mx[u]))
                actual.append(singles(g,s[u],y,tau,ep))
            p,a=np.concatenate(pred),np.concatenate(actual)
            ref=ref.astype(bool); bg=mx[i]<=2*tau
            label=[name,ds,m,recipe,f,k,T[tj],n]
            key=len(stats)
            cells[key]=label
            for pos in np.flatnonzero((p!=ref)|(a!=ref)):
                first_error('D mismatch',dict(cell=label,u=keys[i[pos]],ref=int(ref[pos]),pred=int(p[pos]),raw=int(a[pos])))
            for pos in np.flatnonzero(p!=bg):
                u=i[pos]
                small.append(dict(cell=key,u=keys[u],q=q[pos].tolist(),D=int(p[pos]),gap=int(mx[u]),path=paths[u]))
            if name=='010' and k>=3:
                member=tuple(keys[u] for u in i[ref])
                group=(ds,m,tj)
                assert groups.setdefault(group,member)==member
            cn=lambda x:int(x.sum())
            stats.append(dict(cell=key,source=name,dataset=ds,model=m,recipe=recipe,query=f,design_k=k,tau=T[tj],actual_k=n,
                       N=len(i),D=cn(ref),K=cn(hits),TP=cn(p&ref),TN=cn(~p&~ref),FP=cn(p&~ref),FN=cn(~p&ref),
                       raw_disagree=cn(a!=ref),threshold_only_FP=cn(bg&~ref),threshold_only_FN=cn(~bg&ref),
                       direct_only_FP=cn((di[i]<=2*tau)&~ref),equal=cn(mx[i]==2*tau),near25=cn(abs(mx[i]-2*tau)<=25),
                       tau_grid=tau,epsilon_grid=ep))
            for j,u in enumerate(i):
                yield [key,keys[u],q[j].tolist(),int(ref[j]),int(p[j]),int(a[j]),int(hits[j]),int(mx[u]),int(di[u]),paths[u]]
    def visual_cells(ds,m,ids,g,s):
        keys=[token('COCO' if ds=='coco' else 'OI',x) for x in ids]
        axes[ds]=g.axis
        pre=prepared(g,s,EPS)
        for (f,k,tj),block in groups10(ds,m,ids):
            data=[]
            for i,r in block:
                if r['status']!='evaluated' or r.get('boundary'):
                    excluded.append(dict(dataset=ds,model=m,query=f,k=k,tau=T[tj],unit=keys[i],status='boundary' if r.get('boundary') else r['status']))
                    continue
                q=list(dict.fromkeys(r['q']))
                assert len(q)==len(r['single'])==len(r['q']) and (not k or len(q)==k)
                d=all(x in (0,1) for x in r['single'])
                data.append((i,q,d,d and (r['joint'] is None or r['joint']>1)))
            row,=[v for v in visual if (v['dataset'],v['model'],v['family'],int(v['k']),float(v['tau']))==(ds,m,f,k,T[tj])]
            assert [len(data),sum(x[2] for x in data),sum(x[3] for x in data)]==[int(row[a]) for a in ('N','D','K')]
            prior[ds,m,f,k,tj]=len(data)
            yield from compare('010',ds,m,'independent' if ds=='coco' else 'fivefold',f,k,tj,g,s,keys,data,EPS,pre)
        print('010',ds,m,len(prior),round(time.perf_counter()-start,1),flush=True)
    def long_cells(ds,m,pack):
        ids,axis,edges,data,fixed,meta=pack
        axes[ds]=axis; g=Dag(axis,edges)
        keys=[token(ds,x) for x in ids]; idx={x:i for i,x in enumerate(keys)}
        fixed_q=tops(fixed,axis)
        for tier in ['primary','expanded']+(['audio'] if ds=='FSD' else []):
            audio_variant=tier=='audio'
            stem='audio' if audio_variant else f'cal-{ds}-{m}-{tier}'
            info=read(LONG/(stem+'.statistics.json'))
            assert info['axis']==axis
            with zipfile.ZipFile(ORDER) as z:
                codes=z.read(stem+'.order')
            block=co.defaultdict(list)
            for r,c in zip(rows(LONG/(stem+'.samples.jsonl.gz')),codes,strict=True):
                key=(r['g'],'fixed',r['t']) if audio_variant else (r['r'],r['q'],T.index(r['t']))
                block[key].append((idx[r['u']],r,c))
            for recipe in sorted({k[0] for k in block}):
                ep=EPS//2 if recipe=='cos_raw_numeric' else EPS
                if audio_variant:
                    variant=info['variants'][recipe*3]
                    assert recipe==variant['variant']
                    g=Dag(axis,sorted(set(map(tuple,edges))-set(map(tuple,variant['removed']))))
                    s=meta['grid']
                else:
                    s=scores(ds,recipe,data,meta,info['parameters'].get(recipe))
                pre=prepared(g,s,ep)
                self_q=tops(s,axis)
                for rec,track,tj in sorted(k for k in block if k[0]==recipe):
                    qs=fixed_q if track=='fixed' else self_q
                    records=[]
                    for i,r,c in block[rec,track,tj]:
                        q=[r['a'][x] for x in PERMUTATIONS[c]]
                        if qs[i].tolist()!=q:
                            first_error('bit order',dict(stem=stem,u=keys[i],expected=qs[i].tolist(),decoded=q))
                        bits.update(rows=1,nonidentity=int(c!=0),changed=int(decode(r['a'],0,r['m'])!=decode(r['a'],c,r['m'])))
                        records.append((i,q,r['d'],r['k']))
                    assert len(records)==len(keys)
                    yield from compare('LONG-audio' if audio_variant else 'LONG',ds,m,rec,track,4,tj,g,s,keys,records,ep,pre)
            print(stem,len(codes),dict(bits),round(time.perf_counter()-start,1),flush=True)
    def run():
        ids,axis,edges,s=old('siglip')
        yield from visual_cells('old601','siglip',ids,Dag(axis,edges),s)
        for ds,m,pack in allsets():
            if ds!='FSD':
                ids,axis,edges,data,fixed,meta=pack
                if ds=='OI':
                    s=meta['grid']
                else:
                    src=next(b for b in read(V/'visual-run-index.json')['runs'] if b['dataset']=='coco' and b['model']==m)['calibration']
                    s=grid(expit((data['cos']-src['fit_mu'])/src['fit_sd']))
                yield from visual_cells('common' if ds=='OI' else 'coco',m,ids,Dag(axis,edges),s)
            yield from long_cells(ds,m,pack)
    dump_rows(E/'members.jsonl.gz',run())
    csv_out(E/'confusion.csv',stats)
    dump_rows(E/'small-exceptions.jsonl.gz',small)
    dump_rows(E/'skipped.jsonl.gz',excluded)
    dump(E/'axes.json',axes)
    ref=read(e(R,'013')/'verification.json')['edit_masks']
    assert bits['rows']==ref['rows'] and bits['changed']==ref['named_edit_set_changes']
    assert len(prior)==len(visual) and len(groups)==21 and sum(k[3]>=3 for k in prior)==85
    assert sum(r['N'] for r in stats if r['source']=='LONG')==sum(int(x['executed']) for x in table(LONG/'calibration.csv') if x['status']=='PASS')
    summary=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy_version,platform=platform.system(),
          elapsed_seconds=time.perf_counter()-start,script=sha(Path(__file__)),inputs=sha(H/'inputs.json'),
          cells10=len(prior),k3_design=85,identical_groups=len(groups),bits=bits,skipped=len(excluded),
          small_exceptions=len(small),first_discrepancy=None,rows=sum(r['N'] for r in stats))
    dump(E/'audit.json',summary)
    print(summary)
if __name__=='__main__':
    check()
    audit()
