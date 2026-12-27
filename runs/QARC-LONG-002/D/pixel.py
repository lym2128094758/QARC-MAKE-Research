"""Frozen score mapping; COCO-Stuff official analysis JPEGs only. One checkpoint per 64 images."""
import os,sys,json,time,hashlib,subprocess,platform,traceback,gzip
from pathlib import Path
from datetime import datetime,timezone
from concurrent.futures import ThreadPoolExecutor
H=Path(__file__).resolve().parent
R=H.parents[1]
sys.path[:0]=[str(R/'QARC-NEXT-010'),str(R/'QARC-NEXT-018')]
import m6,inputs as I
from m6 import np,Image,BytesIO,sha256,load,evidence,digest,checked,expit
def now():return datetime.now(timezone.utc).isoformat()
def save(p,x):
    tmp=p.with_suffix('.tmp');tmp.write_bytes((json.dumps(x,ensure_ascii=False,indent=1)+'\n').encode());tmp.replace(p)
def rank(x):return np.lexsort((np.broadcast_to(lex,x.shape),-x),axis=1)[:,:4]
def check(s,q):
    d=I.replay(s,q,t,edges,False)
    k=d&~I.replay(s,q,t,edges,True)
    # Reverse envelope cross-check on every observation.
    ii=np.arange(len(q));a=np.ones(len(q),bool);b=~a
    for mode in (0,1):
        for v in q.T:
            l=np.maximum(s-t,0);h=np.minimum(s+t,I.S)
            if mode:l[ii[:,None],q]=h[ii[:,None],q]=s[ii[:,None],q]
            l[ii,v]=0;h[ii,v]=I.S
            for x,y in reversed(edges):l[:,x]=np.maximum(l[:,x],l[:,y]-I.EPS)
            if mode:b|=(l<=h).all(1)
            else:a&=(l<=h).all(1)
    assert (a==d).all() and (k==(a&~b)).all()
    return d,k
def perturb(r):
    key=r['id'];raw=(pix/f'{key}.jpg').read_bytes()
    assert sha256(raw).hexdigest()==r['sha256']
    with Image.open(BytesIO(raw)) as f:x=np.asarray(f.convert('RGB'))
    rng=np.random.default_rng(int.from_bytes(sha256(f'pixel|{seed}|{key}'.encode()).digest()[:8],'big'))
    return Image.fromarray(np.clip(np.rint(x+rng.normal(0.,8.,x.shape)),0,255).astype('uint8'))
def one(seed):
    target=cache/str(seed);target.mkdir(exist_ok=True)
    dest=out/f'{seed}.json';raw=dest.with_suffix('.jsonl.gz')
    if dest.exists():
        receipt=load(dest);assert receipt['sha256']==digest(raw) and receipt['implementation']==code
        print('skip verified',seed);return
    started=time.perf_counter();utc=now();blocks=[];stamps=[];diff=None
    for i in range(0,len(ids),64):
        store=target/f'{i}.npz';meta=store.with_suffix('.json');part=manifest[i:i+64]
        if meta.exists():
            m=load(meta);assert digest(store)==m['sha256'] and m['implementation']==code
            with np.load(store,allow_pickle=False) as f:cos=f['cos']
            if i==0:diff=m['diff']
        else:
            v=[]
            for j in range(0,len(part),8):
                ims=list(pool.map(perturb,part[j:j+8]))
                batch=encode(ims)
                if i+j==0:
                    diff=float(np.abs(batch-np.concatenate([encode([im]) for im in ims])).max())
                    assert diff<=1.e-4
                v.append(batch)
            cos=np.concatenate(v);m6.npz_atomic(store,cos=cos)
            save(meta,dict(implementation=code,sha256=digest(store),diff=diff))
        assert cos.shape==(len(part),len(axis)) and np.isfinite(cos).all()
        stamps.append(digest(store));blocks.append(cos)
        if i%512==0 or i+64>=len(ids):print(now(),seed,min(i+64,len(ids)),flush=True)
    x=np.concatenate(blocks)
    s=np.rint(expit((x.astype(float)-params['center'])/params['scale'])*2**40).astype('int64')*25
    report=[];rows=[]
    for arm,q in [('fixed',fixed),('own',rank(s))]:
        d,k=check(s,q);joint=d&baseD
        report.append(dict(arm=arm,N=len(ids),D=int(d.sum()),K=int(k.sum()),common=int(joint.sum()),exit=int((baseD&~d).sum()),enter=int((d&~baseD).sum()),gain=int((joint&k&~baseK).sum()),loss=int((joint&~k&baseK).sum()),query_equal=int((q==fixed).all(1).sum())))
        rows.extend([I.token('coco',u),arm,v.tolist(),int(a),int(b),int(c),int(e)] for u,v,a,b,c,e in zip(ids,q,baseD,baseK,d,k))
    tmp=raw.with_suffix('.part')
    with gzip.GzipFile(str(tmp),'wb',mtime=0) as f:
        for row in rows:f.write(I.pack(row)+b'\n')
    tmp.replace(raw)
    rec=dict(experiment_id='NEXT024-pixel',run_id=str(seed),git_commit=ref,implementation=code,dataset='COCO-Stuff',dataset_version='2017 val/007B',dataset_hash=mh,model='CLIP ViT-B/32',model_checkpoint=recipe['clip_weights']['ViT-B/32']['sha256'],method='RGB Gaussian 8/255 fp32',configuration='D/PLAN.json',seed=seed,split='analysis',sample_count=len(ids),metric_definition='D and K at 0.20; joint D transitions',start_time=utc,end_time=now(),runtime=time.perf_counter()-started,hardware=torch.cuda.get_device_name(),environment=[platform.python_version(),torch.__version__,np.__version__],exit_status=0,output_path=raw.name,failure_reason=None,sha256=digest(raw),score_hash=sha256(x.tobytes()).hexdigest(),block_digest=sha256(I.pack(stamps)).hexdigest(),batch_max_error=diff,peak_gpu_bytes=torch.cuda.max_memory_allocated(),summary=report)
    save(dest,rec);print('done',seed,report,flush=True)
if __name__=='__main__':
    import torch
    plan=load(H/'PLAN.json')
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    out=H/'pixel';out.mkdir(exist_ok=True)
    ref=subprocess.check_output(['git','log','-1','--format=%H','--','pixel.py','PLAN.json'],cwd=H,text=True).strip()
    proto,desc,manifest=m6.locked_inputs()
    manifest=[r for r in manifest if r['role']=='analysis'];ids=[r['id'] for r in manifest];mh=sha256(I.pack(manifest)).hexdigest()
    pix=I.A/'QARC-NEXT-007B/media/jpg'
    params=load(evidence('007B')/'vit-fit-parameters.json')
    axis,edges=I.graph('coco');lex=np.argsort(np.argsort(axis));t=I.S//5
    clean,s,_=I.scores('coco','vit');assert clean==ids and len(ids)==3998
    fixed=rank(s);baseD,baseK=check(s,fixed)
    assert (baseD.sum(),baseK.sum())==(3833,91)
    recipe=dict(load(R/'QARC-NEXT-006/protocol.json')['inference'],clip_fp32_recovery=True)
    code=sha256(I.pack([digest(H/'pixel.py'),digest(H/'PLAN.json'),mh,recipe,params,digest(Path(I.__file__))])).hexdigest()
    cache=I.A/'QARC-LONG-002'/'pixel'/code;cache.mkdir(parents=True,exist_ok=True)
    print(now(),ref,'clean',len(ids),baseD.sum(),baseK.sum(),code,flush=True)
    sys.modules.pop('score',None)
    with torch.inference_mode(),ThreadPoolExecutor(max_workers=2) as pool:
        encode,*_=m6.load_engine(I.A,recipe,'vit',[n['prompt_name'] for n in desc['nodes']],'cuda')
        for seed in plan['seeds']:
            try:one(seed)
            except Exception:
                traceback.print_exc();torch.cuda.empty_cache()
    assert all((out/f'{v}.json').exists() for v in plan['seeds'])
