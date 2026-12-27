"""Grouped forest audit. Uses historical factors ONLY for sensitivity; no independent proof delegated to them."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
from collections import Counter,defaultdict
from hashlib import sha256
from itertools import product
from datetime import datetime,timezone
import json,csv,gzip,subprocess,sys,platform,time,io,math,traceback,warnings
import numpy as np,scipy
from scipy.special import expit
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import coo_matrix
if not __debug__:raise RuntimeError('Do not run with -O')
H=Path(__file__).resolve().parent
R=H.parents[1]; E=R/'QARC-NEXT-018/evidence'; F=R/'QARC-NEXT-016/followup'
A=Path(os.environ.get('QARC_ASSETS','E:/QARC-Research-Assets'))
def read(p):return json.loads(p.read_bytes())
def lines(p):
    with gzip.open(p,'rb') as f: yield from map(json.loads,f)
def sha(p):
    with open(p,'rb') as s:return __import__('hashlib').file_digest(s,'sha256').hexdigest()
def raw(x):return json.dumps(x,ensure_ascii=False,separators=(',',':')).encode()
def digest(x):return sha256(raw(x)).hexdigest()
def put(p,b):
    tmp=p.with_suffix(p.suffix+'.part')
    tmp.write_bytes(b)
    os.replace(tmp,p)
def save(p,x):put(p,raw(x)+b'\n')
def table(p,rows):
    f=io.StringIO()
    c=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
    c.writeheader();c.writerows(rows);put(p,f.getvalue().encode())
def dt():return datetime.now(timezone.utc).isoformat()
def git(*v):return subprocess.check_output(['git',*v],cwd=R.parent).decode().strip()
plan=read(H/'PLAN.json');S=25*2**40;eps=S//10
INDEX=R/'QARC-NEXT-010/evidence/visual-run-index.json'
ASSETS=R/'QARC-NEXT-016/inputs.json'
NPZ=dict(vit='public-rebuild-v1/predictions/vit-full/scores.npz',siglip='QARC-NEXT-003/siglip-full/scores.npz',oidv2='QARC-NEXT-010/resnet-old/scores.npz')
def uid(i):return sha256(('QARC-LONG-001:OI:'+str(i)).encode()).hexdigest()[:20]
def inputs(tag):
    p=read(E/(tag+'.json'));ds=p['graph']
    model={a['cell']:a['model'] for a in p['audit']}
    grids={};groups=None;hashes={}
    for m in sorted(set(model.values())):
        src=NPZ[m]; hashes[src]=sha(A/src)
        assert hashes[src]==read(ASSETS)['assets_sha256'][src]
        r=next(r for r in read(INDEX)['runs'] if (r['dataset'],r['model'])==(ds,m))
        cal=r['calibration']
        with np.load(A/src,allow_pickle=False) as z:
            ids=z['ids'].tolist();labels=z['mids'].tolist();col=[labels.index(k) for k in p['axis']]
            keys=[uid(i) for i in ids]
            if groups is None:groups=sorted(set(keys))
            assert sorted(keys)==groups and len(groups)==3000
            if ds=='old601': x=z['scores'][:,col].astype(float)
            else:
                x=z['logits'][:,col].astype(float)
                for cf in cal['calibration']:
                    at=np.array([cal['folds'][u]==cf['fold'] for u in ids])
                    x[at]=expit((x[at]-cf['mu'])/cf['sigma'])
            y=(np.rint(x*2**40).astype(np.int64)*25)
            grids[m]={k:v for k,v in zip(keys,y)}
    assert len({(c,u) for c,u,*_ in p['records']})==len(p['records'])
    scores=np.stack([grids[model[c]][u] for c,u,*_ in p['records']])
    for s,r in zip(scores,p['records']):assert sha256(s.astype('<i8').tobytes()).hexdigest()==r[-1]
    return p,groups,scores,hashes

def direct(p,scores,X):
    # Repeated vectorized *lower* propagation; each check duplicates a positive for every one-point release.
    edges=[p['edges'][e] for e in X]
    rec=p['records'];n=len(rec);ok=np.zeros(n,dtype=bool)
    levels={}
    for a,b in reversed(edges):levels[a]=max(levels.get(a,0),1+levels.get(b,0))
    assert all(levels[a]>levels.get(b,0) for a,b in edges)
    # Group by child height; aggregate multiple children of a parent with maximum.at.
    batches=defaultdict(list)
    for a,b in edges:batches[levels[a]].append((a,b))
    releases=[(i,v) for i,(_,_,q,_,_) in enumerate(rec) for v in q]
    for j in range(0,len(releases),768):
        ix,edit=map(np.asarray,zip(*releases[j:j+768]));s=scores[ix]
        t=np.array([rec[i][3] for i in ix])[:,None]
        lo=np.maximum(0,s-t);hi=np.minimum(S,s+t)
        for g,i in enumerate(ix):
            q=rec[i][2];lo[g,q]=s[g,q];hi[g,q]=s[g,q]
        lo[np.arange(len(ix)),edit]=0;hi[np.arange(len(ix)),edit]=S
        for h in sorted(batches):
            # One call per raw edge avoids allocating a full transitive closure.
            for a,b in batches[h]:np.maximum(lo[:,a],lo[:,b]-eps,out=lo[:,a])
        ok[ix[(lo<=hi).all(axis=1)]]=True
    return ok.astype(np.int64)

def linear(p,tag,additional=None):
    # x on every original arc; l is the indicator of a lost claim. No path input.
    edges=p['edges'];m=len(edges);n=len(p['records'])
    inc=defaultdict(list)
    for i,(u,v) in enumerate(edges):inc[v].append(i)
    rows=[];cols=[];lo=[];hi=[]
    def add(idx,a,b):
        rows.extend([len(lo)]*len(idx));cols.extend(idx);lo.append(a);hi.append(b)
    for idx in inc.values():add(idx,1,1)
    for _,i,v,B,z in lines(E/(tag+'-cuts.jsonl.gz')):
        assert B==[e for e,(a,b) in enumerate(edges) if z[b]-z[a]>eps]
        add(B+[m+i],1,np.inf)
    if additional is not None:add(additional,0,len(additional)-1)
    mat=coo_matrix((np.ones(len(rows)),(rows,cols)),shape=(len(lo),m+n)).tocsc()
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Unrecognized options detected.*')
        r=milp(np.r_[np.zeros(m),np.ones(n)],integrality=1,bounds=Bounds(0,1),
             constraints=LinearConstraint(mat,lo,hi),options={'mip_rel_gap':0.,'threads':1,'time_limit':120,'random_seed':0})
    assert r.success and r.mip_gap==0 and np.abs(r.x-np.rint(r.x)).max()<1e-8
    y=np.rint(r.x).astype(int);assert (mat@y>=lo).all() and (mat@y<=hi).all()
    return np.flatnonzero(y[:m]).tolist(),np.flatnonzero(y[m:]).tolist(),float(r.mip_dual_bound)
def audit(p,scores,tag):
    chosen=p['rounds'][p['winner']]['selected']
    assert direct(p,scores,chosen).nonzero()[0].tolist()==p['rounds'][p['winner']]['lost']
    results=[]
    for no,ban in enumerate([None,chosen]):
        X,claimed,bound=linear(p,tag,ban);actual=np.flatnonzero(direct(p,scores,X)).tolist()
        assert len(claimed)==round(bound)==p['exact_loss'] and set(claimed)<=set(actual)
        results.append(dict(method='cut_milp',excluded_reference=bool(no),selected=X,bound=bound,
            objective=len(claimed),mip_gap=0,claimed_loss=claimed,actual_loss=actual,
            additional_violations=sorted(set(actual)-set(claimed)),different_parent_count=len(set(X)-set(chosen))))
        print(tag,'milp',no,'objective',len(claimed),'realized',len(actual),'changed',results[-1]['different_parent_count'],flush=True)
    return results

def build(p):
    inc=defaultdict(list);edges=p['edges']
    for i,(a,b) in enumerate(edges):inc[b].append(i)
    options={b:sorted(v,key=lambda i:p['axis'][edges[i][0]]) for b,v in sorted(inc.items())}
    scope={b for b,v in options.items() if len(v)>1}
    table={(c,u):(q,children,mask) for c,u,q,_,children,mask in lines(F/'factors.jsonl.gz')}
    factors=[];comp=[{v} for v in sorted(scope)]
    for i,(c,u,q,*_) in enumerate(p['records']):
        query,vs,mask=table[c,u];assert query==q
        if not vs: assert mask==[1];continue
        weights=np.array(mask).reshape(tuple(len(options[v]) for v in vs))
        factors.append((i,c,vs,weights));arr=[v for v in comp if v.intersection(vs)]
        comp=[v for v in comp if v not in arr]+[set.union(*arr)]
    blocks=[]
    for vv in comp:
        variables=sorted(vv)
        alts=np.array(list(product(*(range(len(options[b])) for b in variables))))
        unit=[(i,c,vs,x) for i,c,vs,x in factors if vs[0] in vv]
        losses=np.zeros((len(unit),len(alts)),dtype=np.int64)
        for j,(i,c,vs,mask) in enumerate(unit):
            losses[j]=1-mask[tuple(alts[:,variables.index(v)] for v in vs)]
        blocks.append((variables,alts,np.array([t[0] for t in unit],dtype=int),np.array([t[1] for t in unit],dtype=int),losses))
    return options,blocks

def choose(opts,blocks,w,last=False):
    X={v:vs[0] for v,vs in opts.items()};lost=np.zeros(len(w),dtype=int);ties=1
    for vv,alts,ix,_,loss in blocks:
        cost=w[ix]@loss; best=np.flatnonzero(cost==cost.min())
        ties*=len(best);j=best[-1] if last else best[0]
        for v,a in zip(vv,alts[j]):X[v]=opts[v][a]
        lost[ix]=loss[:,j]
    return sorted(X.values()),lost,ties
def replay(opts,blocks,X,n):
    lost=np.zeros(n,dtype=int);X=set(X)
    for vv,alts,ix,_,loss in blocks:
        ix0=[next(j for j,e in enumerate(opts[b]) if e in X) for b in vv]
        selected=np.flatnonzero((alts==ix0).all(axis=1))
        assert len(selected)==1
        lost[ix]=loss[:,selected[0]]
    return lost

def resample(p,groups,blocks):
    cfg=plan['bootstrap'];n=cfg['count'];u={k:j for j,k in enumerate(groups)}
    drawn=np.random.default_rng(cfg['seed']).integers(0,len(groups),size=(n,len(groups)),dtype=np.int64)
    weights=np.stack([np.bincount(idx,minlength=len(groups)) for idx in drawn])
    w=weights[:,[u[r[1]] for r in p['records']]]
    total=w.sum(axis=1);shared=np.zeros(n,dtype=int);cells=shared.copy();tie=np.ones(n,dtype=object);active_tie=tie.copy()
    for vv,alts,ix,c,loss in blocks:
        cost=w[:,ix]@loss
        z=cost.min(axis=1);shared+=z
        ntie=(cost==z[:,None]).sum(axis=1)
        tie*=ntie
        if len(ix):active_tie*=ntie
        for k in np.unique(c):
            scope=c==k
            cells+=(w[:,ix[scope]]@loss[scope]).min(axis=1)
    assert (shared>=cells).all() and (total>=shared).all()
    rows=[]
    for j,(K,L,C) in enumerate(zip(total,shared,cells)):
        rows.append(dict(replicate=j,seed=cfg['seed'],unique_images=np.count_nonzero(weights[j]),weights_sha=sha256(weights[j].astype('<i8').tobytes()).hexdigest(),
                         K=K,shared=L,per_cell=C,extra=L-C,shared_rate=L/K if K else '',per_cell_rate=C/K if K else '',extra_rate=(L-C)/K if K else '',tie_count=tie[j],active_tie_count=active_tie[j]))
    return rows
def validate(p,scores,groups,opts,blocks):
    hold=[];allcases=[];seen={};cfg=plan['holdout'];N=len(p['records'])
    def trial(name,X,seed,mask,train,opt,ties=None):
        key=tuple(X)
        if key not in seen:
            truth=replay(opts,blocks,X,N)
            actual=direct(p,scores,X)
            assert np.array_equal(truth,actual)
            seen[key]=truth
        loss=seen[key];k=int(mask.sum());l=int(loss@mask)
        assert l>=opt
        hold.append(dict(seed=seed,method=name,K=k,train_K=int(train.sum()),train_loss=int(train@loss),test_loss=l,
                         rate=l/k if k else '',regret=l-opt,train_ties=ties if ties is not None else '',forest_sha=digest(X)))
    uids=np.array([z[1] for z in p['records']])
    for seed in cfg['seeds']:
        order=np.random.default_rng(seed).permutation(len(groups));train_keys=set(np.array(groups)[order[:2400]])
        assert len(train_keys)==2400
        w=np.array([u in train_keys for u in uids],dtype=int);test=1-w
        X,loss,ties=choose(opts,blocks,w)
        X2,loss2,t2=choose(opts,blocks,w,last=True)
        assert t2==ties and w@loss==w@loss2
        JO,L,_=choose(opts,blocks,test);opt=int(L@test)
        for name,k in [('first',sorted(v[0] for v in opts.values())),('last',sorted(v[-1] for v in opts.values())),('trained',X),('trained_last',X2),('oracle',JO)]:
            trial(name,k,seed,test,w,opt,ties if name.startswith('trained') else None)
        for s in cfg['random_seeds']:
            rng=np.random.default_rng(np.random.SeedSequence([s,2]))
            P=sorted(v[rng.integers(len(v))] if len(v)>1 else v[0] for b,v in opts.items())
            trial('random_'+str(s),P,seed,test,w,opt)
        allcases.append(dict(seed=seed,heldout=sorted(set(groups)-train_keys),train_sha=digest(sorted(train_keys))))
        print(p['scope'],'holdout',seed,'test K',int(test.sum()),'trained',int(test@loss),'oracle',opt,'ties',ties,flush=True)
    assignments=[dict(hash=digest(k),selected=list(k),lost=np.flatnonzero(v).tolist()) for k,v in seen.items()]
    return hold,dict(splits=allcases,forests=assignments)
def study(tag,out):
    p,groups,s,hashes=inputs(tag)
    mil=audit(p,s,tag);save(out/'milp.json',mil)
    opts,blocks=build(p);w=np.ones(len(p['records']),dtype=np.int64)
    base=[]
    for last in [False,True]:
        X,l,t=choose(opts,blocks,w,last=last)
        assert int(l.sum())==p['exact_loss'] and np.array_equal(l,direct(p,s,X))
        base.append(dict(last=last,ties=t,selected=X,lost=np.flatnonzero(l).tolist()))
    save(out/'ties.json',base)
    meta=dict(assets=hashes,input=p['event_sha'],models=sorted({r['model'] for r in p['audit']}),groups=digest(groups),
              K=len(p['records']),images_with_positive=len({u for c,u,*_ in p['records']}),cells=len(p['audit']),full_ties=t,block_sizes=[len(z[1]) for z in blocks])
    if tag!='cell25':
        boot=resample(p,groups,blocks)
        table(out/'bootstrap.csv',boot)
        print(tag,'bootstrap',len(boot),'avg loss',np.mean([x['shared'] for x in boot]),flush=True)
        hold,assign=validate(p,s,groups,opts,blocks)
        table(out/'holdout.csv',hold);save(out/'assignments.json',assign)
    return meta
def main():
    assert git('show','d95d77e:runs/QARC-LONG-002/B/PLAN.json').strip()==(H/'PLAN.json').read_text('utf8').strip()
    src={x.name:sha(x) for x in [H/'study.py',H/'PLAN.json',F/'factors.jsonl.gz',INDEX,ASSETS]}
    for tag in ('cell25','common','old601'):
        inp={**src,**{x.name:sha(x) for x in (E/(tag+'.json'),E/(tag+'-cuts.jsonl.gz'))}}
        uid=digest(inp)[:12];out=H/'evidence'/f'{tag}-{uid}';out.mkdir(exist_ok=True,parents=True)
        path=out/'registry.json'
        if path.exists():
            done=read(path)
            if done['exit_status']=='PASS':
                assert all(sha(out/f)==s for f,s in done['outputs'].items())
                assert all(sha(A/f)==s for f,s in done['meta']['assets'].items())
                print('verified and skipped',tag,uid);continue
            raise RuntimeError('Preserved incomplete record. Diagnose and version code before rerun.')
        now=time.perf_counter()
        status=dict(experiment_id='LONG-002/B',run_id=tag+'-'+uid,git_commit=git('rev-parse','HEAD'),
                    inputs=inp,dataset='Open Images V4 old validation',dataset_version=tag,dataset_hash=inp[tag+'.json'],
                    model_checkpoint='frozen cached scores, hashes in meta.assets',method='weighted integer enumeration, original-edge checks and independent MILP',
                    configuration='PLAN.json',seed=[831001,*plan['holdout']['random_seeds']],split='grouped bootstrap and five training splits' if tag!='cell25' else 'cell pilot only',
                    sample_count=3000,metric_definition='Number of original positive condition records lost by one shared forest',
                    start_time=dt(),hardware='Ryzen 9 7845HX CPU, one thread',environment=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,os=platform.system()),
                    output_path=str(out.relative_to(H)),exit_status='RUNNING',failure_reason='')
        save(path,status)
        try:
            status['meta']=study(tag,out);status['exit_status']='PASS'
        except BaseException:
            status['failure_reason']=traceback.format_exc().replace(str(H),'<B>').replace(str(A),'<assets>')
            status['exit_status']='FAIL';raise
        finally:
            status.update(end_time=dt(),runtime=time.perf_counter()-now,outputs={f.name:sha(f) for f in out.iterdir() if f!=path})
            save(path,status)
if __name__=='__main__':main()
