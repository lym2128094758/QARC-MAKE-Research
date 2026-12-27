"""Run one bounded CPU worker. Result files are immutable; Resume only adds missing tasks."""
from engine import *
from datetime import datetime,timezone
import traceback,msvcrt
def stamp():return datetime.now(timezone.utc).isoformat()
def jobs(ds):
    yield 'base',0
    for j,s in enumerate(seeds):
        if j<10:
            if ds=='OI':yield 'crossfit5',s
            yield 'ensemble',s
            yield 'subset',s
            if ds=='FSD':yield 'upload',s
        yield 'random',s
        if ds=='OI':yield 'delete',s
def git(*args):return sp.check_output(['git',*args],cwd=R).decode().strip()
def seal():
    names=['runs/QARC-LONG-002/A/'+n for n in ['engine.py','run.py','PLAN.json']]+['runs/QARC-LONG-001/datasets.py','runs/QARC-LONG-001/io_long.py','runs/QARC-NEXT-011/models.py','runs/QARC-NEXT-011/io11.py']
    for p in names:assert (R/p).read_bytes().replace(b'\r\n',b'\n')==sp.check_output(['git','show','HEAD:'+p],cwd=R)
    return abbreviated({p:digest(R/p) for p in names})
def run(ds,m,only,seal_sha,commit):
    ids,axis,links,x,fit,fixed,meta=load(ds,m)
    keys=[token(ds,u) for u in ids];g=graph(axis,links)
    sample_order=np.argsort([key('audit',0,u).hex() for u in ids])
    x0,s0=fit_scores(x,fit,meta,ids,'independent',0)
    historical=meta['grid'] if ds=='OI' else x0
    own=top(historical,axis)
    fixedq=top(fixed,axis) if ds=='OI' else own
    source=dict(x=arr(x),fit=arr(fit),axis=abbreviated(axis),edges=abbreviated(links),keys=abbreviated(keys),
        fit_keys=abbreviated(meta['fit_ids']),baseline=arr(historical),fixed=arr(fixedq),uploaders=abbreviated(meta.get('uploaders',[])))
    sig=abbreviated([source,seal_sha,sys.version,numpy_ver:=np.__version__,scipy.__version__])
    baseline={}
    root=H/'shards'/f'{ds}-{m}'
    now=time.monotonic()
    for f,s in jobs(ds):
        if only and f!='base':break
        if time.monotonic()-now>1200:raise TimeoutError('model resource cap')
        name=f'{f}-{s}'
        file=root/(name+'.json.gz')
        chk=root/(name+'.sha256')
        if file.exists() or chk.exists():
            assert file.exists() and chk.exists() and digest(file)==chk.read_text().strip(),('incomplete shard',name)
            obj=json.loads(gzip.decompress(file.read_bytes()))
            assert obj['signature']==sig and obj['seed']==s and obj['method']==f and obj['dataset']==ds and obj['model']==m
            if f=='base':
                for row in obj['cells']:baseline[row['track'],row['tau']]=np.column_stack([unpacked(v,len(ids)) for v in row['bits']])
            continue
        start=stamp();tick=time.monotonic()
        rec=dict(experiment_id='LONG-002/A',run_id=f'{ds}-{m}-{name}',git_commit=commit,dataset=ds,dataset_version={'OI':'Open Images V4 validation','COCO':'COCO-Stuff validation 2017','FSD':'FSD50K admitted groups'}[ds],dataset_hash=source,
                 model=m,model_checkpoint='runs/QARC-NEXT-010/'+('audio' if ds=='FSD' else 'visual')+'-freeze.json',method=f,configuration='PLAN.json',seed=s,split='fixed evaluation, disjoint fit or cross-fit as indicated',sample_count=len(ids),metric_definition='D=all singletons feasible; K=D and no one-edit solution',start_time=start,hardware='Ryzen 9 7845HX CPU 1 thread',environment=[platform.python_version(),numpy_ver,scipy.__version__],output_path=file.relative_to(H).as_posix(),failure_reason=None,signature=sig,cells=[])
        def cell(track,z,q,gg,ref):
            state=score(z,q,gg)
            checked,test_sha=oracle(z,q,gg[0],state[0],sample_order)
            qsha=arr(q.astype('<i4'));ssha=arr(z);graph_sha=abbreviated(gg[0])
            for tau,raw in zip(taus,state,strict=True):
                d,k,inf=raw.T
                if f=='base':baseline[track,tau]=raw
                a,b,_=baseline[ref,tau].T
                if f=='random':assert np.array_equal(a,d)
                if f=='delete':assert not (a&~d).any() and not (a&~b&k).any()
                if ds=='OI' and f=='base' and track=='fixed' and tau==20:
                    assert (int(k.sum()),int(d.sum()))=={'vit':(121,2795),'siglip':(19,174),'oidv2':(3,2431)}[m]
                if track=='own' and ds=='OI' and f=='base':assert np.array_equal(baseline['fixed',tau][:,0],d)
                rec['cells'].append(dict(track=track,tau=tau,ref=ref,query_sha=qsha,score_sha=ssha,graph_sha=graph_sha,
                    coverage=int(len(np.unique(q))),N=len(d),D=int(d.sum()),K=int(k.sum()),infeasible=int(inf.sum()),unresolved=0,empty=0,
                    common_D=int((a&d).sum()),enter_D=int((~a&d).sum()),exit_D=int((a&~d).sum()),lost=int((b&~k).sum()),new=int((~b&k).sum()),
                    new_from_entry=int((k&~a).sum()),common_delta_K=int((a&k).sum()-(d&b).sum()),bits=list(map(packed,raw.T)),
                    oracle_n=checked if tau==20 else 0,oracle_index_sha=test_sha if tau==20 else None))
            return state
        if f=='base':
            rec.update(keys=keys,independent=s0)
            if ds=='OI':cell('fixed',historical,fixedq,g,'fixed')
            cell('own',historical,own,g,'own')
            if ds=='OI':cell('independent',x0,top(x0,axis),g,'independent')
        elif f=='random':
            q=np.array([rng(f,s,i).choice(len(axis),4,False) for i in ids])
            cell('random',historical,q,g,'own')
        elif f=='delete':
            perm=sorted(links,key=lambda uv:key(f,s,'|'.join(uv)))
            prior=None
            for pct in (10,20):
                keep=perm[len(links)*pct//100:]
                gg=graph(axis,keep)
                after=cell('drop'+str(pct),historical,fixedq,gg,'fixed')
                if prior is not None:
                    assert not (prior[:,:,0]&~after[:,:,0]).any()
                    assert not (prior[:,:,0]&~prior[:,:,1]&after[:,:,1]).any()
                prior=after
        else:
            z,info=fit_scores(x,fit,meta,ids,f,s);rec.update(info)
            if f=='crossfit5':fixedstate=cell('fixed',z,fixedq,g,'fixed')
            selfstate=cell('own',z,top(z,axis),g,'own' if f=='crossfit5' or ds!='OI' else 'independent')
            if f=='crossfit5':assert np.array_equal(fixedstate[:,:,0],selfstate[:,:,0])
        rec.update(end_time=stamp(),runtime=time.monotonic()-tick,exit_status='PASS')
        atomic(file,gzip.compress(serial(rec).encode(),mtime=0))
        atomic(chk,(digest(file)+'\n').encode())
        print(stamp(),rec['run_id'],[(c['K'],c['D']) for c in rec['cells'] if c['tau']==20],round(rec['runtime'],3),flush=True)
def main():
    commit=git('rev-parse','HEAD');finger=seal()
    with open(H/'worker.lock','a+b') as lock:
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        failures=[]
        planjobs=[(ds,m) for ds,models in plan['datasets'].items() for m in models]
        for ds,m in planjobs:
            if '--anchor' in sys.argv and ds!='OI':continue
            try:run(ds,m,'--anchor' in sys.argv,finger,commit)
            except Exception as exc:
                ident=f'{ds}-{m}-{time.time_ns()}'
                dump(H/'failures'/(ident+'.json'),dict(when=stamp(),git_commit=commit,exit_status='FAIL',run_id=ident,failure_reason=repr(exc),stack=traceback.format_exc().replace(str(R),'<repo>').replace(str(A),'<assets>')))
                failures.append(ident);print('FAILED',ident,repr(exc),flush=True)
        print('exit',stamp(),'failed',failures,flush=True)
        if failures:sys.exit(1)
if __name__=='__main__':main()
