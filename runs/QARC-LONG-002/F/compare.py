"""Fixed operating point, independent policy feasibility and exhaustive random withdrawals."""
import os,sys,hashlib,time,gzip,json,itertools,subprocess,platform
from pathlib import Path
from datetime import datetime,timezone
from collections import Counter
for k in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import numpy as np
import scipy
from scipy.special import expit
H=Path(__file__).resolve().parent;R=H.parents[2];Z=H.parents[1]/'QARC-NEXT-008'
sys.path.insert(0,str(Z));sys.path.insert(0,str(H.parents[1]/'QARC-NEXT-018'))
from protocol import sources,read,rows,check,save_rows,dump,digest
from inputs import graph,token,A,S,EPS
if not __debug__:raise RuntimeError('assertions required')
T=S//5
def now():return datetime.now(timezone.utc).isoformat()
def data(kind):
    paths=sources(A);refs=read(Z/'protocol.json')['inputs_sha256']
    def prior(s):
        key=kind+'_'+s
        return check(paths[key],refs[key])
    def arch(s):
        file=Z/'evidence'/(kind+'-'+s+'.jsonl.gz')
        sha=read(Z/'evidence/artifact-index.json')['artifacts']['evidence/'+file.name]['sha256']
        return list(rows(check(file,sha)))
    axis,edges=graph('old601' if kind=='old' else 'coco')
    with np.load(prior('raw'),allow_pickle=False) as f:
        ids=f['ids'].tolist();assert f['mids'].tolist()==axis
        p=read(prior('params'))
        if kind=='old':p=p['parameters']['standardized']
        scores=expit((f['cos'].astype(float)-p['center'])/p['scale'])
    values=np.rint(scores*2**40).astype(np.int64)*25
    q=np.lexsort((np.broadcast_to(np.argsort(np.argsort(axis)),scores.shape),-scores),axis=1)[:,:4].copy()
    repair=arch('repair-baselines')
    assert [r['id'] for r in repair]==ids and [r['q'] for r in repair]==q.tolist()
    events=[{r['id']:r for r in arch(f'm5-delta{b}')} for b in (0,1)]
    assert set(events[0])==set(events[1])
    if kind=='old':
        with np.load(prior('labels'),allow_pickle=False) as f:
            a={x:i for i,x in enumerate(f['ids'])};b={x:i for i,x in enumerate(f['mids'])}
            y=f['labels'][np.ix_([a[k] for k in ids],[b[k] for k in axis])]
            assert set(np.unique(y))=={-1,0,1}
    else:
        annotation={r['id']:r for r in rows(prior('annotation')) if r['role']=='analysis'}
        names=read(prior('graph'))['nodes']
        y=np.full(values.shape,-1,dtype=np.int8)
        for i,x in enumerate(ids):
            packet=annotation[x]
            for v,name in enumerate(names):
                if name['label_id'] is not None and str(name['label_id']) in packet['direct_present_area']:y[i,v]=1
                elif name['id'] in packet['ancestor_implied_present']:y[i,v]=2
    return ids,axis,edges,values,q,repair,events,y
def permitted(s,q,edges,free=None,shown=None):
    # Fix every displayed label except optional one. Background has its original box.
    lo=np.maximum(s.T-T,0);hi=np.minimum(s.T+T,S)
    r=np.arange(len(q))
    if shown is None:shown=s.T[q.T,r]
    lo[q.T,r]=hi[q.T,r]=shown
    if free is not None:lo[free,r]=0;hi[free,r]=S
    for a,b in edges:hi[b]=np.minimum(hi[b],hi[a]+EPS)
    return np.all(lo<=hi,axis=0)
def policy_status(s,q,edges,repair):
    n=len(q);r=np.arange(n)
    act={};diagnostics={}
    v=s.T[q.T,r]
    act['unchanged']=np.logical_and.reduce([s[:,b]-s[:,a]<=EPS for a,b in edges])
    act['fixed']=permitted(s,q,edges)
    candidates=np.stack([permitted(s,q,edges,free=a) for a in q.T])
    act['exact']=candidates.any(axis=0)
    act['lowest']=act['fixed']|candidates[-1]
    act['threshold']=act['fixed']|((v[-1]<S//2)&candidates[-1])
    diagnostics['threshold_eligible']=int((v[-1]<S//2).sum())
    minimum=np.array([5 if x['l0'] is None else x['l0'] for x in repair])
    assert np.array_equal(act['exact'],minimum<=1) and np.array_equal(act['fixed'],minimum==0)
    for k in ('greedy','confidence_order'):
        ix=np.flatnonzero(minimum<5)
        qs=np.sort(q[ix],axis=1)
        z=np.array([repair[i][k]['displayed'] for i in ix])
        assert np.all((z>=0)&(z<=S))
        diff=s[ix][np.arange(len(ix))[:,None],qs]!=z
        assert all(qs[j][diff[j]].tolist()==repair[i][k]['edits'] for j,i in enumerate(ix))
        assert permitted(s[ix],qs,edges,shown=z.T).all()
        ok=np.zeros(n,bool);ok[ix]=diff.sum(axis=1)<=1
        act[k]=ok
    for method,sign,eps in [('MCM',1,0),('up_eps',1,EPS),('down_eps',-1,EPS)]:
        z=s.T.copy()
        if sign>0:
            for a,b in reversed(edges):z[a]=np.maximum(z[a],z[b]-eps)
        else:
            for a,b in edges:z[b]=np.minimum(z[b],z[a]+eps)
        assert all((z[b]-z[a]<=eps).all() for a,b in edges)
        delta=abs(z-s.T)
        edits=(delta[q.T,r]>0).sum(axis=0)
        delta[q.T,r]=0
        outside=(delta>T).any(axis=0)
        act[method]=(edits<=1)&~outside
        diagnostics[method]=dict(background_violations=int(outside.sum()),too_many_edits=int((edits>1).sum()),both=int((outside&(edits>1)).sum()))
    assert all(not (x&~act['exact']).any() for x in act.values())
    return act,diagnostics
def withdrawal(s,q,edges,events,ids,ds):
    ix=np.array([i for i,name in enumerate(ids) if name in events[0]])
    x=s[ix];a=q[ix];orders=list(itertools.permutations(range(4)));r=np.arange(len(ix))
    table=np.zeros((2,16,len(ix)),bool)
    for mask in range(16):
        keep=[j for j in range(4) if not mask>>j&1]
        rem=a[:,keep]
        table[0,mask]=permitted(x,rem,edges)
        table[1,mask]=table[0,mask]
        for u in rem.T:table[1,mask]|=permitted(x,rem,edges,u)
    result=[];summary=[]
    for b in range(2):
        assert table[b,15].all()
        costs=np.zeros((len(ix),24),np.int8)
        for j,order in enumerate(orders):
            paths=[sum(1<<l for l in order[:n]) for n in range(5)]
            costs[:,j]=np.argmax(table[b,paths],axis=0)
        exact=costs.min(axis=1)
        for i,k in enumerate(ix):
            e=events[b][ids[k]]
            assert e['q']==a[i].tolist()
            names={v:j for j,v in enumerate(e['q'])}
            def count(policy):
                z=e['policies'][policy]
                mask=sum(1<<names[v] for v in z['removed'])
                assert table[b,mask,i]
                return len(z['removed'])
            assert count('exact')==exact[i]
            observed=[len(v['removed']) for v in e['policies']['random']]
            assert observed==[int(costs[i,orders.index(tuple(names[v] for v in order))]) for order in e['random_orders']]
            result.append(dict(key=token(ds,ids[k]),b=b,exact=int(exact[i]),low=count('lowest'),violation=count('violation'),
                all_costs=costs[i].tolist(),historical50=float(np.mean(observed)),feasible_masks=[int(t) for t in np.flatnonzero(table[b,:,i])]))
        curr=[v for v in result if v['b']==b]
        avg=lambda k:float(np.mean([v[k] for v in curr]))
        summary.append(dict(b=b,N=len(ix),exact=avg('exact'),lowest=avg('low'),violation=avg('violation'),historical50=avg('historical50'),
            uniform24=float(costs.mean()),uniform_optimal=float((costs==exact[:,None]).mean()),always_optimal=int((costs==exact[:,None]).all(axis=1).sum()),
            max_abs_50_error=max(abs(y['historical50']-np.mean(y['all_costs'])) for y in curr),violation_suboptimal=sum(y['violation']>y['exact'] for y in curr)))
    return result,summary
def run(kind):
    begin=now();tick=time.perf_counter()
    ids,axis,edges,s,q,repair,events,y=data(kind)
    ds='old601' if kind=='old' else 'coco'
    act,diagnostic=policy_status(s,q,edges,repair)
    withdrawals,ws=withdrawal(s,q,edges,events,ids,ds)
    key=[token(ds,i) for i in ids]
    queries=y[np.arange(len(y))[:,None],q]
    frequency=(y==1).sum(axis=0)[q]-(queries==1)
    minimum=frequency.min(axis=1)
    known=(queries!=-1).sum(axis=1)
    positive=np.array([u in events[0] for u in ids])
    assert not (act['exact'] & positive).any()
    detail=[dict(key=k,labels=queries[i].tolist(),q=q[i].tolist(),support=frequency[i].tolist(),event=bool(positive[i]),legal=[n for n,m in act.items() if m[i]]) for i,k in enumerate(key)]
    def cohort(mask):
        return dict(N=int(mask.sum()),K=int(positive[mask].sum()),legal={name:int(v[mask].sum()) for name,v in act.items()})
    strata={name:cohort((minimum>=a)&(minimum<b)) for name,a,b in [('0',0,1),('1-4',1,5),('5-19',5,20),('20+',20,100000)]}
    missing={str(j):cohort(known==j) for j in range(5)}
    save_rows(H/(kind+'-decisions.jsonl.gz'),detail)
    save_rows(H/(kind+'-withdraw.jsonl.gz'),withdrawals)
    answers=dict(experiment_id='LONG-002/F',run_id=kind,dataset=kind,dataset_version='OI V4 old validation' if kind=='old' else 'COCO-Stuff val 2017',
        dataset_hash=read(Z/'protocol.json')['inputs_sha256'][kind+'_raw'],model='ViT-B/32',model_checkpoint='NEXT-008/protocol.json',method='fixed own top4 policies / full permutation',
        configuration='PLAN.json',seed=None,split='archived independent fit and historical analysis',sample_count=len(ids),metric_definition='valid under fixed query, background and one displayed edit; uniform prefix length',
        start_time=begin,hardware='Ryzen 9 7845HX CPU',environment=[platform.python_version(),np.__version__,scipy.__version__],
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R).decode().strip(),output_path=kind+'-summary.json',exit_status='PASS',failure_reason=None,
        full=cohort(np.ones(len(ids),bool)),diagnostics=diagnostic,withdraw=ws,minimum_other_image_positive_support=strata,query_annotation_count=missing,
        query_labels=dict(Counter(map(int,queries.ravel()))),end_time=now(),runtime=time.perf_counter()-tick)
    dump(H/(kind+'-summary.json'),answers);print(kind,answers['full'],ws,flush=True)
if __name__=='__main__':
    for kind in ['old','coco']:run(kind)
