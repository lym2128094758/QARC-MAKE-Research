"""Exploratory real-score stress grid. One observed population, no model selection."""
from pathlib import Path
import sys,time,json,hashlib,os,csv,gzip,itertools,platform,subprocess,traceback,datetime
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parents[1]/'QARC-NEXT-018'))
from inputs import *
from collections import Counter
HERE=Path(__file__).resolve().parent
OUT=HERE/'grid';OUT.mkdir(exist_ok=True)
seeds=read(HERE/'PLAN.json')['seeds']
perc=[0,1,2,5,10,15,20,30,40,50,75,100]
levels=[1,5,10,20,30,40,50]
code=sha(Path(__file__))
def cells():
    for ds in ['common','coco']:
        for f in [0,5,10,20]:
            for t in perc:yield ds,'budget',f,t,0,4
        for k in [1,2,3,8,16,32]:yield ds,'size',10,20,0,k
        for arm in ['direct','wrongbox','both','flat','drop_multi','first','last','round2','round10','round100','scale50','scale150','temperature05','temperature2','threshold30','threshold50','threshold70']:
            yield ds,arm,10,20,0,4
        for seed in seeds:
            for arm in ['gauss','uniform','combined']:
                for level in levels:yield ds,arm,10,20,seed,level
def pct(t):return S*t//100
def path(n,E,direct):
    down=[{} for _ in range(n)]
    for u,v in reversed(E):
        down[u][v]=1
        if not direct:
            for j,k in down[v].items():down[u][j]=min(down[u].get(j,n),k+1)
    return [(i,j,k) for i,d in enumerate(down) for j,k in d.items()]
@lru_cache(None)
def base(ds):
    axis,E=graph(ds)
    ids,x,fixed=scores(ds,'vit')
    q=np.array(queries(ds,'vit')['fixed_vit',4]) if ds=='common' else np.lexsort((np.broadcast_to(np.argsort(np.argsort(axis)),x.shape),-x),axis=1)[:,:4]
    return ids,x,q,E
def case(c):
    ds,arm,eps,t,seed,w=c
    ids,x,q,E=base(ds);n,m=x.shape
    idx=np.arange(n);inc=Counter(b for a,b in E)
    if arm in ('first','last','drop_multi','flat'):
        if arm=='flat':E=[]
        elif arm=='drop_multi':E=[e for e in E if inc[e[1]]==1]
        else:
            sel={v:u for u,v in (reversed(E) if arm=='first' else E)}
            E=[(u,v) for u,v in E if u==sel[v]]
    if arm.startswith('round'):
        d=int(arm[5:]);x=np.rint(np.rint(x.astype(float)/S*d)/d*S).astype('int64')
    if arm.startswith('scale'):x=np.clip(np.rint((x-S/2)*(int(arm[5:])/100)+S/2),0,S).astype('int64')
    if arm.startswith('temperature'):
        a=x.astype(float)/S;b=2 if arm.endswith('05') else .5
        x=np.rint(S*a**b/(a**b+(1-a)**b)).astype('int64')
    if arm in ('gauss','uniform','combined'):
        rng=np.random.default_rng(int.from_bytes(sha256(f'{ds}|{seed}|noise'.encode()).digest()[:8],'big'))
        z=(rng.uniform(-1,1,x.shape) if arm=='uniform' else rng.normal(size=x.shape))
        x=np.clip(x+np.rint(z*pct(w)).astype('int64'),0,S)
        if arm=='combined':
            perm=np.random.default_rng(seed).permutation(len(E));keep=set(perm[len(E)//10:])
            E=[e for j,e in enumerate(E) if j in keep]
            q=np.lexsort((np.broadcast_to(np.argsort(np.argsort(graph(ds)[0])),x.shape),-x),axis=1)[:,:4]
    if arm=='size' or arm.startswith('threshold'):
        q=np.lexsort((np.broadcast_to(np.argsort(np.argsort(graph(ds)[0])),x.shape),-x),axis=1)[:,:w if arm=='size' else 8]
        if arm.startswith('threshold'):q=np.where(x[idx[:,None],q]>=pct(int(arm[9:])),q,-1)
    a=path(m,E,arm in ('direct','both'))
    if a:src,dst,h=map(np.array,zip(*a))
    masks=np.zeros((n,m+1),dtype='int64')
    masks[idx[:,None],q]=1<<np.arange(q.shape[1])
    masks[:,-1]=0;size=(q>=0).sum(1)
    D=np.ones(n,bool);K=~D;J=~D;zero=D.copy()
    for i in range(0,n,128):
        if not a:continue
        sl=slice(i,i+128);r=masks[sl];b=r[:,src];d=r[:,dst];end=b|d
        g=x[sl][:,dst]-x[sl][:,src]-h*pct(eps)
        wrong=arm in ('wrongbox','both')
        bad=g>2*pct(t)
        D[sl]=~(bad if wrong else bad&(size[sl,None]>((b>0).astype(int)+(d>0)))).any(1)
        J[sl]=(bad if wrong else bad&(end==0)).any(1)
        block=g>pct(t)*((b==0).astype(int)+(d==0))
        zero[sl]=~block.any(1)
        if wrong:
            end=np.where((b>0)&(d>0)&(g>pct(t)),0,end)
        K[sl]=D[sl]&(np.bitwise_and.reduce(np.where(block,end,-1),axis=1)==0)
    valid=size>0;D&=valid;K&=valid
    flags=valid.astype('uint8')+2*D.astype('uint8')+4*K.astype('uint8')+8*J.astype('uint8')+16*zero.astype('uint8')
    assert not (D&J).any()
    return x,q,E,flags,size
def run(c):
    started=time.perf_counter();utc=lambda:datetime.datetime.now(datetime.timezone.utc).isoformat()
    begin=utc();ds,arm,e,t,seed,w=c
    key='-'.join(map(str,c));file=OUT/(key+'.json')
    if file.exists():
        r=read(file);assert r['code']==code and sha256(bytes.fromhex(r['bits'])).hexdigest()==r['result_sha'];return
    x,q,E,b,k=case(c)
    ref=case_ref[ds]
    valid=(b&1)>0;d=(b&2)>0;pos=(b&4)>0;good=(ref&2)>0;orig=(ref&4)>0;common=d&good
    # Reverse propagation check for all positives and 100 deterministic non-events, across valid conditions.
    check=0
    if arm not in ['wrongbox','both','direct'] and e==10 and t==20:
        ii=np.unique(np.r_[np.flatnonzero(pos|orig),np.flatnonzero(valid&~pos)[:100]])
        for n in sorted(set(k[ii])-{0}):
            ix=ii[k[ii]==n];s=x[ix];Q=q[ix,:n]
            a=replay(s,Q,pct(t),E,False);z=a&~replay(s,Q,pct(t),E,True)
            assert (a==d[ix]).all() and (z==pos[ix]).all(),c
            check+=len(ix)
    r=dict(code=code,git_commit=commit,experiment_id='NEXT022-024',run_id=key,dataset=ds,dataset_version='010 old OI validation / COCO 2017 val',dataset_hash=hashes[ds],model='ViT-B/32',model_checkpoint='NEXT006 protocol clip_weights ViT-B/32',method=arm,configuration=c,seed=seed or None,split='old analysis',sample_count=len(b),metric_definition='bit 1 valid,2 D,4 K,8 joint infeasible,16 zero edits; exclude empty',start_time=begin,end_time=utc(),runtime=time.perf_counter()-started,hardware=platform.machine(),environment=[platform.python_version(),np.__version__],exit_status=0,output_path='grid/'+file.name,failure_reason=None,
        bits=b.tobytes().hex(),result_sha=sha256(b.tobytes()).hexdigest(),query_sha=sha256(q.astype('<i8').tobytes()).hexdigest(),score_sha=sha256(x.tobytes()).hexdigest(),edges=len(E),verified=check,
        N=int(valid.sum()),empty=int((~valid).sum()),D=int(d.sum()),K=int(pos.sum()),joint_infeasible=int((valid&(b&8>0)).sum()),zero=int((valid&(b&16>0)).sum()),common=int(common.sum()),gains=int((common&pos&~orig).sum()),losses=int((common&~pos&orig).sum()),lost_original=int((orig&~pos).sum()),new_events=int((pos&~orig).sum()))
    tmp=file.with_suffix('.part');tmp.write_bytes(pack(r)+b'\n');tmp.replace(file)
if __name__=='__main__':
    if '--plan' in sys.argv:
        (HERE/'grid-plan.json').write_bytes(pack(dict(code=code,scope='paired, exploratory; precommitted, no tuning; combined=gauss+10% deletion+reselect; fixed reference=original top4, eps/tau=.1/.2; 0/empty not pooled',cells=list(cells())))+b'\n');sys.exit()
    plan=read(HERE/'grid-plan.json');assert plan['code']==code
    commit=subprocess.check_output(['git','log','-1','--format=%H','--','sweep.py','grid-plan.json'],cwd=HERE,text=True).strip()
    hashes={};case_ref={};fails=[]
    for ds in ['common','coco']:
        ids,x,q,E=base(ds)
        hashes[ds]=sha256(pack([list(map(str,ids)),E])+x.tobytes()).hexdigest()
        case_ref[ds]=case((ds,'budget',10,20,0,4))[3]
        print('anchor',ds,Counter(case_ref[ds].tolist()),flush=True)
    for i,c in enumerate(plan['cells']):
        try:run(c)
        except Exception as exc:traceback.print_exc();fails.append(c)
        if i%20==0:print(i,len(plan['cells']),len(fails),flush=True)
    print('total',i+1,'failed',len(fails));assert not fails
