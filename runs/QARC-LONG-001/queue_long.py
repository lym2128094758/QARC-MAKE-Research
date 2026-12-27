"""Supervisor with whole-task checkpoints, independent workers, and automatic publication."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import time
import traceback

from io_long import HERE,REPO,abbreviated,atomic,digest,dump,e,read
from protocol import MODELS,TIME_LIMIT,FINAL_RESERVE,plan
from publish import freeze_check,publish

CHILD_ENV=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
               NUMEXPR_NUM_THREADS='1',PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1')
OUTS={'statistics.json','samples.jsonl.gz','local-ids.json'}


def files_for_inputs(assets):
    root='public-rebuild-v1'
    local={
      'OI':[f'{root}/papers/bbox_labels_600_hierarchy.json',f'{root}/labels.npz',
            f'{root}/predictions/vit-full/scores.npz','QARC-NEXT-003/siglip-full/scores.npz',
            'QARC-NEXT-010/resnet-old/scores.npz','QARC-NEXT-010/resnet-fit/scores.npz',
            'QARC-NEXT-006/labels.npz',*[f'QARC-NEXT-006/{m}-full/scores.npz' for m in ('vit','siglip')]],
      'COCO':[f'QARC-NEXT-007B/{m}-{part}/scores.npz' for m in ('vit','rn50') for part in ('fit','analysis')]
             +[f'QARC-NEXT-010/coco-siglip-{part}/scores.npz' for part in ('fit','analysis')],
      'FSD':[f'QARC-NEXT-010/audio-scored/{role}-{i:04}.npz' for role,n in [('fit',100),('eval',219)]
                    for i in range(0,n,2)]}
    result={}
    for ds,listed in local.items():
        result[ds]={p:digest(assets/p) if (assets/p).is_file() else None for p in listed}
    paths=['runs/QARC-NEXT-010/visual-freeze.json','runs/QARC-NEXT-010/secondary-freeze.json',
        'runs/QARC-NEXT-010/audio-freeze.json','runs/QARC-NEXT-011/evidence/tables-rebuilt.json',
        'runs/QARC-NEXT-011/evidence/A0.json','runs/QARC-NEXT-008/evidence/old-m5-delta0.jsonl.gz',
        'runs/QARC-NEXT-008/evidence/old-m5-delta1.jsonl.gz','runs/QARC-NEXT-008/evidence/coco-m5-delta0.jsonl.gz',
        'runs/QARC-NEXT-008/evidence/coco-m5-delta1.jsonl.gz','runs/QARC-NEXT-010/evidence/m5-common.raw.jsonl.gz',
        'runs/QARC-NEXT-010/evidence/visual-run-index.json','runs/QARC-NEXT-010/evidence/common-siglip-l0.raw.jsonl.gz',
        'runs/QARC-NEXT-010/evidence/audio-score-summary.json',
        'runs/QARC-NEXT-009/evidence/supervised-assets.json','runs/QARC-NEXT-002/evidence/mid-order.txt',
        'runs/QARC-NEXT-011/models.py','runs/QARC-NEXT-011/oracle.py','runs/QARC-NEXT-011/io11.py','runs/QARC-NEXT-011/rebuild.py']
    result['archives']={name:digest(REPO/name) for name in paths}
    return result


def jobs(smoke=False):
    if smoke:
        return [('smoke-archive','controls.py',['smoke'],None,45),('smoke-intentional-failure','controls.py',['expected-failure'],None,45)]
    items=[('archive','controls.py',['archive'],None,90)]
    for tier in ('primary','expanded'):
        if tier=='expanded':
            items.append(('audio','science.py',['audio'],'FSD',2400))
        for ds,names in MODELS.items():
            for m in names:
                key=f'cal-{ds}-{m}-{tier}'
                items.append((key,'science.py',['calibration','--dataset',ds,'--model',m,'--tier',tier],ds,1500))
        if tier=='expanded':
            items.append(('m5','controls.py',['m5'],None,240))
    return items


def supplemental():
    return [('audio-branches','extended.py',['branches'],'FSD',420),
        *[(f'full-{ds}-{m}','extended.py',['visual','--dataset',ds,'--model',m],ds,2400)
          for ds in ('OI','COCO') for m in MODELS[ds]]]


def fingerprint(args,inventory,ref=None):
    local=inventory.get(args[3],{})
    if ref:
        from hashlib import sha256
        from publish import git
        def committed(path):
            return sha256(git('show',f'{ref}:{path.relative_to(REPO).as_posix()}')).hexdigest()
        entries=git('ls-tree','-z','--name-only',f'{ref}:{HERE.relative_to(REPO).as_posix()}').decode().split('\0')
        source={name:committed(HERE/name) for name in entries if name.endswith('.py')}
        protocol=committed(HERE/'PLAN.json')
    else:
        source={p.name:digest(p) for p in HERE.glob('*.py')}
        protocol=digest(HERE/'PLAN.json')
    return abbreviated([args,source,protocol,inventory['archives'],local])


def accept_prior(queue,inventory,receipts,ref):
    """Reuse revision-2 research receipts after repairing packaging and audio CLI.

    Scores and results stay tied to their original successful worker executable.
    This bridge is specific to revisions recorded in the recovery notes.
    """
    from publish import git
    import ast
    from protocol import TARGET
    if not ref.startswith(('20f0695','7a4b49c')):
        raise ValueError('prior receipt migration is only registered for revisions 2 and 3')
    old_plan=json.loads(git('show',f'{ref}:{TARGET}/PLAN.json'))
    new_plan=read(HERE/'PLAN.json')
    for obj in (old_plan,new_plan):
        obj.pop('runner_revision')
    if old_plan!=new_plan:
        raise ValueError('scientific plan changed')
    for name in ('core.py','datasets.py','io_long.py','controls.py'):
        if (HERE/name).read_bytes()!=git('show',f'{ref}:{TARGET}/{name}'):
            raise ValueError(f'worker dependency changed: {name}')
    def calibration_ast(text):
        tree=ast.parse(text)
        tree.body=[n for n in tree.body if not isinstance(n,ast.FunctionDef) or n.name!='audio_edges']
        return ast.dump(tree)
    if calibration_ast((HERE/'science.py').read_bytes())!=calibration_ast(git('show',f'{ref}:{TARGET}/science.py')):
        raise ValueError('visual calibration worker changed')
    for job in queue:
        key=job[0]
        prior=receipts.get(key)
        if (key!='audio' or ref.startswith('7a4b49c')) and pass_receipt(prior,fingerprint(job,inventory,ref)):
            prior['retained_worker_signature']=prior['signature']
            prior['signature']=fingerprint(job,inventory)
            print('Retained unchanged scientific worker receipt',key,flush=True)


def pass_receipt(receipt,signature):
    if not receipt or receipt.get('status')!='PASS' or receipt.get('signature')!=signature:
        return False
    path=Path(receipt['path'])
    return bool(receipt['files']) and all((path/name).is_file() and digest(path/name)==sha
                                         for name,sha in receipt['files'].items())


def validate_worker(name,path):
    obj=read(path/'statistics.json')
    if name.startswith('cal-'):
        if len(obj['cells']) not in (8,40) or not (path/'samples.jsonl.gz').is_file():
            raise ValueError('calibration output misses planned cells')
        for row in obj['cells']:
            if row['status']=='PASS' and not 0<=row['K']<=row['D']<=row['N']==row['allocated']:
                raise ValueError('invalid scientific counts')
    elif name=='audio' and (obj['rows']!=19053 or len(obj['variants'])!=87):
        raise ValueError('audio acceptance dimensions')
    elif name=='m5' and not obj.get('groups'):
        raise ValueError('empty M5 groups')
    elif name.startswith('full-') and (not obj.get('cells') or obj.get('verified',0)<=0):
        raise ValueError('empty full visual verification')
    elif name=='audio-branches' and len(obj.get('rows',[]))!=27:
        raise ValueError('missing acoustic branches or budgets')


def worker(job,assets,local,deadline,signature):
    name,script,args,ds,budget=job
    started=time.time()
    history=local/'attempts'/name
    history.mkdir(parents=True,exist_ok=True)
    index=time.time_ns()
    for retry in range(3):
        path=history/f'{index}-{retry}'
        path.mkdir()
        log=path/'worker.log'
        command=[sys.executable,'-E','-s','-B','-X','utf8',str(HERE/script),*args,'--out',str(path)]
        if ds:
            command+=['--assets',str(assets)]
        if script=='extended.py':
            command+=['--local',str(local)]
        if shutil.disk_usage(local).free<8*1024**3:
            return dict(status='BLOCKED',signature=signature,reason='可用磁盘低于8 GiB',path=str(path),seconds=0)
        remaining=deadline-time.time()
        if remaining<=0:
            return dict(status='TIME_BUDGET',signature=signature,reason='收尾预留窗口',path=str(path),seconds=0)
        with log.open('wb') as f:
            try:
                process=subprocess.run(command,cwd=REPO,env=CHILD_ENV,stdout=f,stderr=subprocess.STDOUT,
                   timeout=max(1,min(budget,remaining)))
                status='PASS' if process.returncode==0 else 'FAILED'
            except subprocess.TimeoutExpired:
                status='TIME_BUDGET' if time.time()>=deadline-2 else 'FAILED'
                f.write(b'worker exceeded time limit\n')
        message=log.read_bytes().decode('utf8',errors='replace')
        if status=='PASS':
            try:
                validate_worker(name,path)
            except Exception:
                with log.open('ab') as f:
                    f.write(traceback.format_exc().encode())
                status='FAILED'
        if status=='FAILED' and retry<2 and any(x in message for x in ('WinError 32','PermissionError: [Errno 13]','OSError: [Errno 22]')):
            time.sleep(2**retry)
            continue
        files={p.name:digest(p) for p in path.iterdir() if p.name in OUTS}
        rec=dict(status=status,signature=signature,path=str(path),seconds=round(time.time()-started,3),
                 log=str(log),attempt=retry+1,files=files,reason='' if status=='PASS' else message.splitlines()[-1][:400] if message else status)
        dump(path/'receipt.json',rec)
        return rec
    raise RuntimeError('unreachable retry state')


def claim_lock(local):
    lock_path=local/'exclusive.lock'
    lock=lock_path.open('a+b')
    if not lock_path.stat().st_size:
        lock.write(b'0')
        lock.flush()
    lock.seek(0)
    if os.name=='nt':
        import msvcrt
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    else:
        import fcntl
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    return lock


def snapshot(local,receipts,pending,active,started):
    counts=Counter(x['status'] for x in receipts.values())
    obj=dict(first_started_utc=datetime.fromtimestamp(started,timezone.utc).isoformat(),pid=os.getpid(),
        heartbeat_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=round(time.time()-started,1),
        counts=dict(counts),pending=list(pending),active=list(active),log=os.environ.get('QARC_LONG_LOG',str(local/'queue.log')),receipts=receipts)
    dump(local/'STATUS.json',obj)
    return obj


def stage(queue,assets,local,deadline,inventory,receipts,started,pick):
    with ThreadPoolExecutor(max_workers=2) as pool:
        active={}
        pending=list(queue)
        while pending or active:
            while pending and len(active)<2:
                job=pending.pop(0)
                name=job[0]
                sig=fingerprint(job,inventory)
                if pass_receipt(receipts.get(name),sig) and not pick:
                    print('Resume validated skip',name,flush=True)
                    continue
                if job[3] and any(v is None for v in inventory[job[3]].values()):
                    receipts[name]=dict(status='BLOCKED',reason='白名单资产至少一项缺失',signature=sig)
                elif time.time()+max(2,min(job[-1],30))>deadline:
                    receipts[name]=dict(status='TIME_BUDGET',reason='剩余时间不足以启动分片',signature=sig)
                else:
                    active[pool.submit(worker,job,assets,local,deadline,sig)]=name
                    print('START',name,flush=True)
            snapshot(local,receipts,(j[0] for j in pending),active.values(),started)
            dump(local/'receipts.json',receipts)
            if not active:
                break
            complete,_=wait(active,timeout=10,return_when=FIRST_COMPLETED)
            for job in complete:
                name=active.pop(job)
                try:
                    result=job.result()
                except Exception as err:
                    result=dict(status='FAILED',reason=f'{type(err).__name__}: {err}')
                receipts[name]=result
                print('RECEIPT',name,result['status'],result.get('seconds'),flush=True)
    snapshot(local,receipts,[],[],started)
    dump(local/'receipts.json',receipts)


def export(local,receipts,final):
    from report import rebuild
    from writing import reports
    evidence=HERE/'evidence'
    evidence.mkdir(exist_ok=True)
    for name,r in receipts.items():
        public=dict(task=name,status=r['status'],seconds=r.get('seconds'),attempt=r.get('attempt'))
        if r['status']=='PASS':
            path=Path(r['path'])
            for filename in ('statistics.json','samples.jsonl.gz'):
                if (path/filename).is_file():
                    atomic(evidence/f'{name}.{filename}',(path/filename).read_bytes())
        if r.get('log'):
            p=Path(r['log'])
            message=p.read_text(encoding='utf8',errors='replace')
            # Command output includes public cell names and counts, and error paths use aliases.
            message=message.replace(str(REPO),'[WORKTREE]').replace(str(local),'[LOCAL_STATE]')
            message=re.sub(r'(?i)[A-Z]:[/\\][^\r\n"\']+(?=\.npz|\.json|\.py)', '[LOCAL_INPUT]',message)
            atomic(HERE/'logs'/f'{name}.log',message.encode())
        dump(evidence/f'{name}.receipt.json',public)
    result=rebuild(local,receipts,HERE/'figures' if final else None)
    public={'elapsed_seconds':read(local/'STATUS.json')['elapsed_seconds'],
                'phase':'final' if final else 'P0',
            'counts':dict(Counter(x['status'] for x in receipts.values())),
            'tasks':{k:{x:v for x,v in r.items() if x in ('status','seconds','attempt')} for k,r in receipts.items()}}
    dump(HERE/'STATUS.json',public)
    reports(result,receipts,public,final)
    return publish('归档 LONG-001 审计结果' if final else '归档 LONG-001 核心实验阶段',local)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=('prepare','start','resume','smoke','verify','aggregate'))
    p.add_argument('--assets',type=Path,required=True)
    p.add_argument('--local',type=Path,required=True)
    p.add_argument('--freeze',default='')
    p.add_argument('--task')
    p.add_argument('--reuse-freeze')
    a=p.parse_args()
    assets,local=a.assets.resolve(),a.local.resolve()
    if a.action=='prepare':
        dump(HERE/'PLAN.json',plan())
        dump(HERE/'INPUTS.json',dict(inputs=files_for_inputs(assets),python=platform.python_version(),
             platform=platform.system(),cpu_workers=2,blas_threads=1,offline_model_cache=True))
        return
    local.mkdir(parents=True,exist_ok=True)
    if a.action=='smoke':
        local=local/'smoke'
        local.mkdir(exist_ok=True)
    with claim_lock(local):
        frozen=read(HERE/'INPUTS.json')['inputs']
        current=files_for_inputs(assets)
        if current['archives']!=frozen['archives']:
            raise ValueError('stable archives changed')
        for key in MODELS:
            for path,expected in frozen[key].items():
                if current[key][path]!=expected:
                    current[key][path]=None
        inventory=current
        starting=local/'first-start.json'
        started=read(starting)['epoch'] if starting.exists() else time.time()
        if not starting.exists():
            dump(starting,dict(epoch=started))
        receipt_path=local/'receipts.json'
        receipts=read(receipt_path) if receipt_path.exists() else {}
        queue=jobs(a.action=='smoke')
        deadline=started+TIME_LIMIT-FINAL_RESERVE
        if a.action=='smoke':
            stage(queue,assets,local,deadline,inventory,receipts,started,False)
            if [receipts[j[0]]['status'] for j in queue]!=['PASS','FAILED']:
                raise ValueError('smoke failure isolation did not behave as expected')
            return
        if a.action=='aggregate':
            from report import rebuild
            rebuild(local,receipts,local/'redraw')
            return
        if a.action=='verify':
            subset=[j for j in queue+supplemental() if j[0]==a.task]
            if len(subset)!=1:
                raise ValueError('use a registered --task')
            freeze_check(a.freeze)
            isolated=local/'reverify'/str(time.time_ns())
            isolated.mkdir(parents=True)
            dump(isolated/'receipts.json',receipts)
            stage(subset,assets,isolated,min(time.time()+subset[0][-1],started+TIME_LIMIT),inventory,{},started,True)
            return
        freeze_ok=False
        try:
            freeze_check(a.freeze)
            freeze_ok=True
            print('Frozen code and configuration read back from remote',flush=True)
        except (ValueError,subprocess.SubprocessError) as err:
            dump(local/'freeze-blocked.json',dict(reason=type(err).__name__))
            print('Remote freeze gate blocked; only archival tasks run',flush=True)
        if a.reuse_freeze and freeze_ok:
            accept_prior(queue,inventory,receipts,a.reuse_freeze)
        main_stage=[j for j in queue if j[0] in ('archive','audio') or j[0].endswith('-primary')]
        next_stage=[j for j in queue if j not in main_stage]
        for i,subset in enumerate((main_stage,next_stage,supplemental())):
            final=i==2
            if not freeze_ok:
                for j in subset:
                    if j[3]:
                        receipts[j[0]]=dict(status='BLOCKED',reason='待远端冻结配置回读')
                subset=[j for j in subset if not j[3]]
            stage(subset,assets,local,deadline,inventory,receipts,started,False)
            if i==1:
                continue
            try:
                export(local,receipts,final)
            except Exception as err:
                print('EXPORT FAILED',type(err).__name__,err,flush=True)
                traceback.print_exc()
                dump(local/f'export-failed-{time.time_ns()}.json',dict(reason=str(err),phase='final' if final else 'P0'))
                if final:
                    raise
        print('Queue finished; see each task receipt and remote receipt',flush=True)


if __name__=='__main__':
    main()
