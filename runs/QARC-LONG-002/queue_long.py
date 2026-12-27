"""Windows receipt queue. Non-destructive verification by default; new runs use isolated worktrees."""
import os,sys,time,datetime,subprocess as sp,json,hashlib,csv,platform,zipfile,shutil,gzip,traceback
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[1];D=H/'D';M=H.parent/'QARC-NEXT-018'
if not __debug__:raise RuntimeError('do not disable assertions')
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def table(p):
    with p.open(encoding='utf8') as f:return list(csv.DictReader(f))
def write(p,v):
    p=Path(p);tmp=p.with_suffix('.part');tmp.write_bytes((json.dumps(v,ensure_ascii=False,indent=1)+'\n').encode());tmp.replace(p)
def fingerprint(parts):
    x=hashlib.sha256()
    for f in parts:
        p=Path(f);x.update(p.name.encode());x.update(p.read_bytes())
    return x.hexdigest()
def check_grid():
    rows=table(D/'grid.csv');assert len(rows)==562 and len({r['run_id'] for r in rows})==562
    with zipfile.ZipFile(D/'grid.zip') as z:
        assert len(z.namelist())==len(rows)
        for r in rows:
            a=json.loads(z.read(r['run_id']+'.json'))
            b=bytes.fromhex(a['bits'])
            assert len(b)==int(r['sample_count']) and hashlib.sha256(b).hexdigest()==r['result_sha']
            for k,m in [('N',1),('D',2),('K',4)]:assert int(r[k])==sum(bool(v&m) for v in b)
    with gzip.open(D/'structure.jsonl.gz','rb') as f:
        for x,r in zip(map(json.loads,f),table(D/'structure.csv'),strict=True):
            assert x[0]==r['run_id'] and len(x[1])==int(r['edges'])
            for k,j in [('D',2),('K',3)]:assert int.from_bytes(bytes.fromhex(x[j]),'big').bit_count()==int(r[k])
    assert len(table(D/'structure.csv'))==70 and len(table(D/'scale.csv'))==108
    for seed in read(D/'PLAN.json')['seeds']:
        rec=read(D/'pixel'/f'{seed}.json');assert rec['sha256']==digest(D/'pixel'/rec['output_path'])
    print('562 grid cells, 70 graph controls, 108 scale runs, 10 GPU receipts verified')
def registry():
    cols='experiment_id run_id git_commit dataset dataset_version dataset_hash model model_checkpoint method configuration seed split sample_count metric_definition start_time end_time runtime hardware environment exit_status output_path failure_reason'.split()
    rows=[]
    def push(name,r):
        rows.append([name]+[json.dumps(r[k],ensure_ascii=False) if isinstance(r.get(k),(dict,list)) else r.get(k,'') for k in cols])
    for f in [H/'A/registry.csv',D/'grid.csv',D/'structure.csv']:
        for r in table(f):push(f.relative_to(H).as_posix(),r)
    for f in sorted([*D.glob('pixel/*.json'),*H.glob('B/evidence/*/registry.json'),H/'B/analysis-run.json',*H.glob('C/linear-*.json'),H/'C/centroid.json',*H.glob('F/*-summary.json')]):push(f.relative_to(H).as_posix(),read(f))
    for r in read(H/'replica/receipt-01/registry.json'):push('replica/receipt-01/registry.json',r)
    for tag in ['common','old601','cell25']:
        d=read(M/'evidence'/(tag+'.json'))
        push('../QARC-NEXT-018/evidence/'+tag+'.json',dict(experiment_id='NEXT018',run_id=tag,git_commit='e7534d1f83fe13f513fca69f63a443d271ba75a2',dataset='Open Images',dataset_version='V4 old validation',dataset_hash=d['event_sha'],model=sorted({r['model'] for r in d['audit']}),model_checkpoint='NEXT010 visual-run-index, frozen scores',method='direct-edge cut generation',configuration='../QARC-NEXT-018/scope.md',seed='deterministic given ordered queries',split='old validation',sample_count=len(d['records']),metric_definition='minimum loss among equal-weight condition records',hardware='Ryzen 9 7845HX',environment='Python 3.12.14',exit_status='PASS',output_path='../QARC-NEXT-018/evidence/'+tag+'.json',runtime=next(float(line.split()[-1]) for line in (M/'solve-01.log').read_text().splitlines() if line.startswith(tag+' verified raw'))))
    for line in (D/'real.log').read_text().splitlines():
        v=line.split();ds=v[0]
        push('D/real.log',dict(experiment_id='NEXT027',run_id='p2-'+ds,git_commit='2327f0c',dataset=ds,dataset_version='old validation',dataset_hash=next(z['dataset_hash'] for z in table(D/'grid.csv') if z['dataset']==ds),model='ViT',model_checkpoint='NEXT006 protocol',method='P2 vs sequential alternating order',configuration='D/real.py',seed='deterministic',split='analysis',sample_count=int(v[1]),metric_definition='two timed inner loops, seconds',hardware='Ryzen 9 7845HX',environment='Python 3.12.14',exit_status='PASS',output_path='D/real.csv.gz',runtime=float(v[-1])+float(v[-2])))
    meta=read(H/'C/audit.json')['meta'];meta['git_commit']=read(H/'C/provenance.json')['original_evaluation_code'];push('C/audit.json + C/provenance.json',meta)
    for r in table(D/'scale.csv'):
        push('D/scale.csv',dict(experiment_id='NEXT025',run_id='-'.join(r[k] for k in ('n','family','seed')),git_commit=r['git_commit'],dataset='generated DAG',dataset_version='speed.py',dataset_hash=r['input_sha'],model='NA',model_checkpoint='NA',method='P2, sequential, reverse',configuration=[r['n'],r['h'],r['k']],seed=r['seed'],split='engineering',sample_count=1,metric_definition='per query elapsed seconds',start_time=r['start_utc'],end_time=r['end_utc'],runtime=sum(float(r[k]) for k in 'setup graph query validate p2 enumerate reverse warm_p2 warm_enum'.split()),hardware='Ryzen 9 7845HX',environment='3.12.14',exit_status='PASS',output_path='D/scale.csv'))
    for f in sorted((H/'A/failures').glob('*.json')):push(str(f.relative_to(H)).replace('\\','/'),read(f))
    with (H/'EXPERIMENT_REGISTRY.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(['receipt']+cols);w.writerows(rows)
    print('registry',len(rows))
def jobs():
    return {'A':['A/bundle.py'],'B':['B/independent.py'],'C':['C/verify.py'],'D':['queue_long.py','grid'],'F':['F/verify.py'],'edges':['../QARC-NEXT-018/verify.py'],'matching':['../QARC-NEXT-018/pairs.py'],'paper':['../QARC-NEXT-018/check.py']}
def driver(mode):
    import msvcrt
    runtime=H/'_runtime';runtime.mkdir(exist_ok=True)
    status=runtime/'status.json'
    if mode=='Status':print((status if status.exists() else H/'STATUS.json').read_text('utf8'));return
    if mode=='Report':return registry()
    if mode=='grid':return check_grid()
    if mode not in ['Start','Resume','Verify']:raise SystemExit('Start|Status|Resume|Verify|Report')
    for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
    results=read(status)['jobs'] if status.exists() else {}
    with (runtime/'lock').open('a+b') as lock:
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        start=time.monotonic()
        def tick(current):
            write(status,dict(mode=mode,heartbeat=stamp(),pid=os.getpid(),current=current,jobs=results,free_GiB=round(shutil.disk_usage(H).free/2**30,2)))
        for name,cmd in jobs().items():
            code=fingerprint([H/cmd[0],H/'EXPERIMENT_QUEUE.json',H/'queue_long.py'])
            entry=results.get(name,{})
            scope=H/name if (H/name).is_dir() else M
            files=sorted(p for p in scope.rglob('*') if p.is_file() and not any(s in ('_build','__pycache__','shards','grid','_runtime') for s in p.relative_to(scope).parts) and p.suffix not in ('.lock','.pyc'))
            if name=='paper':files+=sorted((R/'paper/internal-v2').rglob('*.*'))
            key=fingerprint(files)
            if mode=='Resume' and entry.get('status')=='PASS' and (entry.get('code'),entry.get('inputs'))==(code,key):
                print(name,'skip verified');continue
            if time.monotonic()-start>19800 or shutil.disk_usage(H).free<8*2**30:
                results[name]={'status':'BLOCKED','reason':'resource limit'};continue
            log=runtime/f'{name}-{time.time_ns()}.log';ts=time.monotonic()
            result={'code':code,'inputs':key,'start':stamp(),'status':'RUNNING','log':log.name};results[name]=result;tick(name)
            with log.open('wb') as stream:
                p=sp.Popen([sys.executable,'-B',str(H/cmd[0]),*cmd[1:]],cwd=R,stdout=stream,stderr=sp.STDOUT)
                while p.poll() is None:
                    if time.monotonic()-ts>1800:p.kill();p.wait();break
                    try:p.wait(timeout=5)
                    except sp.TimeoutExpired:tick(name)
            result.update(end=stamp(),runtime=time.monotonic()-ts,status='PASS' if p.returncode==0 else 'FAILED',exit=p.returncode,sha256=digest(log))
            print(name,result['status'],flush=True);tick(None)
        tick(None)
        if any(v['status']!='PASS' for v in results.values()):raise SystemExit(1)
if __name__=='__main__':driver(sys.argv[1])
