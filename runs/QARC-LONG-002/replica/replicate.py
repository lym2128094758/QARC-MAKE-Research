"""Fresh worktree/venv reproduction. Run under the isolated replica interpreter with -I -B."""
from pathlib import Path
from datetime import datetime,timezone
from hashlib import sha256
import sys,time,os,platform,subprocess,json,csv,io,gzip,traceback
import numpy,scipy
assert __debug__ and sys.flags.isolated and sys.prefix!=sys.base_prefix
assert numpy.__version__=='2.5.5' and scipy.__version__=='1.18.1'
assert all(Path(p.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()) for p in (numpy,scipy))
H=Path(__file__).resolve().parent
W=Path(sys.argv[1]).resolve()
asset=Path(os.environ.get('QARC_ASSETS','E:/QARC-Research-Assets'))
E=W/'runs/QARC-NEXT-018/evidence';out=Path(sys.argv[2]).resolve()
BASE='fafbebd69e88e73e1c84b187c8e1f527c7c0f5b4'
def now():return datetime.now(timezone.utc).isoformat()
def git(*args):return subprocess.check_output(['git',*args],cwd=W)
def write(n,x):(out/n).write_bytes((json.dumps(x,ensure_ascii=False,indent=1)+'\n').encode())
def sha(b):return sha256(b).hexdigest()
def pathsha(p):
    with p.open('rb') as f:return __import__('hashlib').file_digest(f,'sha256').hexdigest()
def clean(s):
    for root,alias in [(W,'<tree>'),(asset,'<assets>'),(Path(sys.prefix),'<venv>'),(H,'<driver>'),(Path.home(),'<user>')]:
        s=s.replace(str(root),alias).replace(root.as_posix(),alias)
    return s
def main():
    assert git('rev-parse','HEAD').decode().strip()==BASE
    assert not git('branch','--show-current').strip() and not git('status','--porcelain').strip()
    assert not (W/'runs/QARC-NEXT-007').exists() and not E.exists()
    out.mkdir(parents=True,exist_ok=False)
    env={k:v for k,v in os.environ.items() if not k.upper().startswith('PYTHON')}
    env.update(PYTHONUTF8='1',PYTHONNOUSERSITE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    assets=json.loads((W/'runs/QARC-NEXT-016/inputs.json').read_bytes())['assets_sha256']
    used=['public-rebuild-v1/papers/bbox_labels_600_hierarchy.json','QARC-NEXT-003/siglip-full/scores.npz',
        'QARC-NEXT-010/resnet-old/scores.npz','public-rebuild-v1/predictions/vit-full/scores.npz',
        'QARC-NEXT-010/coco-siglip-analysis/scores.npz','QARC-NEXT-007B/vit-analysis/scores.npz','QARC-NEXT-007B/rn50-analysis/scores.npz']
    hashes={k:pathsha(asset/k) for k in used}
    assert all(assets[k]==v for k,v in hashes.items())
    sources={p.relative_to(W).as_posix():pathsha(p) for p in (W/'runs').rglob('*') if p.is_file()}
    assert not any(p.startswith('runs/QARC-NEXT-007/') for p in sources)
    write('inputs.json',dict(asset_sha256=hashes,source_sha256=sources))
    E.mkdir()
    commands=['solve.py','certify.py','verify.py --local','pairs.py --make','pairs.py','independent.py']
    runs=[]
    for j,cmd in enumerate(commands):
        folder='QARC-LONG-002/B' if cmd.startswith('independent') else 'QARC-NEXT-018'
        argv=['-B','-s','-E','-X','utf8','-u','runs/'+folder+'/'+cmd.split()[0],*cmd.split()[1:]]
        meta=dict(experiment_id='NEXT-028',run_id='clean-'+str(j+1),git_commit=BASE,dataset='old Open Images / COCO analysis',
                dataset_version='same frozen caches as NEXT-018',dataset_hash=sha(json.dumps(hashes,sort_keys=True).encode()),
                model='ViT, RN50, SigLIP, supervised ResNet-101; subsets according to command',model_checkpoint='see inputs.json, no weight loading',
                method=' '.join(argv),configuration='sparse.txt + requirements-win312.lock + pinned study codes',
                seed='831001 and holdout seeds from B/PLAN.json' if j==5 else 'recorded queries, historical random stream 20261226' if j<2 else 'no resampling',
                split='old validation / analysis; no official NEXT-007 test',sample_count=[3822,10421,10421,3822,3822,2000][j],
                unit=['optimization record incidences including 121 repeated pilot','positive condition records','positive condition records','optimization incidences','optimization incidences','grouped optimization replicates'][j],
                metric_definition='sealed artifact byte identity and original assertions',start_time=now(),hardware='Ryzen 9 7845HX CPU, single-thread BLAS',
                environment=dict(os=platform.platform(),python=platform.python_version(),numpy=numpy.__version__,scipy=scipy.__version__,venv=True,user_site=False),
                output_path=f'{j+1:02d}-{cmd.split()[0][:-3]}.log',failure_reason='')
        begin=time.perf_counter()
        p=subprocess.run([sys.executable,*argv],cwd=W,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=300)
        log=clean(p.stdout.decode('utf8',errors='replace').replace('\r\n','\n'))
        (out/meta['output_path']).write_bytes(log.encode())
        meta.update(runtime=time.perf_counter()-begin,end_time=now(),exit_status=p.returncode,failure_reason='' if not p.returncode else log[-500:])
        runs.append(meta);write('registry.json',runs)
        print(cmd,'exit',p.returncode,'seconds',round(meta['runtime'],3),log.strip().splitlines()[-1])
        if p.returncode:raise RuntimeError(cmd)
    # Read original produced artifacts only after the entire clean independent run.
    expected=git('ls-tree','--name-only',BASE+':runs/QARC-NEXT-018/evidence').decode().splitlines()
    assert set(expected)=={p.name for p in E.iterdir()}
    matches=[]
    for f in sorted(expected):
        b=git('show',BASE+':runs/QARC-NEXT-018/evidence/'+f);c=(E/f).read_bytes()
        matches.append(dict(file=f,original_bytes=len(b),new_bytes=len(c),original_sha256=sha(b),new_sha256=sha(c),match=b==c))
    f=io.StringIO();w=csv.DictWriter(f,fieldnames=list(matches[0]),lineterminator='\n');w.writeheader();w.writerows(matches)
    (out/'byte-check.csv').write_bytes(f.getvalue().encode())
    assert all(m['match'] for m in matches)
    print('byte-identical',len(matches),'artifacts',sum(m['new_bytes'] for m in matches),'bytes')
    table=[]
    for name in ['cell25','common','old601']:
        p=json.loads((E/(name+'.json')).read_bytes());pairs=json.loads((E/(name+'-pairs.json')).read_bytes())
        upper=min(len(a['lost']) for a in p['rounds']);lower=len(pairs)
        assert upper==lower==p['exact_loss']
        table.append(dict(scope=name,cells=len(p['audit']),N=sum(r['N'] for r in p['audit']),K=len(p['records']),retained=len(p['records'])-upper,
            pair_lower=lower,forest_upper=upper,gap=upper-lower,loss_rate=upper/len(p['records'])))
    f=io.StringIO();w=csv.DictWriter(f,fieldnames=list(table[0]),lineterminator='\n');w.writeheader();w.writerows(table)
    (out/'forest-table.csv').write_bytes(f.getvalue().encode())
    with gzip.open(E/'conflicts.jsonl.gz','rb') as f: z=list(map(json.loads,f))
    q=[u for c,u,query,t,k,bad in z if k==3]
    write('endpoint-summary.json',dict(positives=len(z),two=sum(r[4]==2 for r in z),three=len(q),unique_images=len(set(q)),
        runtimes_seconds=sum(r['runtime'] for r in runs),all_inputs_checked=len(hashes),source_files=len(sources)))
if __name__=='__main__':main()
