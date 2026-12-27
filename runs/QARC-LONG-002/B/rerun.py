"""Full replay to an isolated new directory. The original study.py command skips sealed results."""
from study import *
if __name__=='__main__':
    import tempfile
    info=dict(start_time=dt(),git_commit=git('rev-parse','HEAD'),experiment_id='B-clean-replay',run_id=sha(H/'rerun.py')[:12],dataset='Open Images old validation',
        dataset_version='same as study',dataset_hash={},model='frozen',model_checkpoint='see registries',method='byte replay in temporary directory',
        configuration='PLAN.json',seed=plan['holdout']['random_seeds']+[831001],split='same as study',sample_count=3000,
        metric_definition='byte-level equivalence to sealed outputs excluding run metadata',hardware=platform.machine(),environment=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__),
        exit_status='RUNNING',output_path='stdout',failure_reason='')
    timer=time.perf_counter()
    with tempfile.TemporaryDirectory(prefix='replay-',dir=H) as root:
        try:
            for name in ['cell25','common','old601']:
                previous=next((H/'evidence').glob(name+'-*'));obj=read(previous/'registry.json')
                dest=Path(root)/name;dest.mkdir()
                m=study(name,dest)
                assert m==obj['meta']
                info['dataset_hash'][name]=m['input']
                hashes={p.name:sha(p) for p in dest.iterdir()}
                print(name,'generated artifacts',len(hashes),'differing files',[k for k in hashes if hashes[k]!=obj['outputs'].get(k)])
                assert hashes==obj['outputs']
            info['exit_status']='PASS'
        except BaseException:
            info['exit_status']='FAIL';info['failure_reason']=traceback.format_exc().replace(str(H),'<B>');raise
        finally:
            info.update(end_time=dt(),runtime=time.perf_counter()-timer)
            print(json.dumps(info,ensure_ascii=False))
