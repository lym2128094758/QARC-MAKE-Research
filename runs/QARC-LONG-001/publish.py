"""Scoped, noninteractive, fast-forward-only Git publication."""
from pathlib import Path
import os
import re
import subprocess

from io_long import HERE,REPO,digest,dump,atomic
from protocol import ORIGIN,TARGET

ROOT='refs/heads/main'
FROZEN=('paper','runs/QARC-NEXT-007')
ENV=dict(os.environ,GIT_TERMINAL_PROMPT='0')
TEXT={'.py','.ps1','.json','.md','.csv','.txt','.sha256','.svg','.log'}
OK=TEXT|{'.png','.gz'}
SECRET=re.compile(rb'-----BEGIN [A-Z ]*PRIVATE KEY-----|github_pat_[A-Za-z0-9_]{20,}|gh[pousr]_[A-Za-z0-9]{30,}|(?:https?://)[^\s/:]+:[^\s/@]+@')


def git(*args,seconds=60):
    return subprocess.check_output(['git','-c','credential.interactive=never',*args],
        cwd=REPO,stderr=subprocess.STDOUT,env=ENV,timeout=seconds)


def remote():
    for args in [('remote','get-url','origin'),('remote','get-url','--push','origin')]:
        if git(*args).decode().strip()!=ORIGIN:
            raise ValueError('unexpected Git remote')
    value=git('ls-remote','--exit-code','origin',ROOT).decode().split()[0]
    return value


def freeze_check(freeze):
    current=remote()
    git('fetch','--no-tags','origin',ROOT)
    if git('rev-parse','FETCH_HEAD').decode().strip()!=current:
        raise ValueError('remote changed during fetch')
    git('merge-base','--is-ancestor',freeze,current)
    for p in sorted(HERE.iterdir()):
        if p.suffix in ('.py','.ps1') or p.name in ('PLAN.json','INPUTS.json','RUN.md'):
            stored=git('show',f'{freeze}:{TARGET}/{p.name}')
            if stored!=p.read_bytes():
                raise ValueError(f'frozen code differs: {p.name}')
    return current


def check(relative):
    p=REPO/relative
    if not p.is_file():
        return
    if p.name!='.gitattributes' and p.suffix not in OK:
        raise ValueError(f'file type outside release scope: {relative}')
    if p.stat().st_size>12*1024**2:
        raise ValueError(f'release artifact larger than 12 MiB: {relative}')
    v=p.read_bytes()
    if p.suffix=='.gz':
        import gzip
        v=gzip.decompress(v)
    if SECRET.search(v):
        raise ValueError(f'potential credentials in {relative}')
    if p.suffix=='.gz' and re.search(rb'"(?:id|imageid|uploader|path|score|logits)"\s*:',v,re.I):
        raise ValueError(f'identity, path or scores field in public sample artifact: {relative}')


def manifest():
    files=[]
    for p in sorted(HERE.rglob('*')):
        if p.is_file() and '__pycache__' not in p.parts and p.name not in ('checksums.sha256','STATUS.json','remote-receipt.json'):
            path=p.relative_to(REPO).as_posix()
            check(path)
            files.append((p.relative_to(HERE).as_posix(),digest(p)))
    atomic(HERE/'checksums.sha256',''.join(f'{v}  {p}\n' for p,v in files).encode())


def verify(ref):
    sha=git('rev-parse',ref).decode().strip()
    root=git('show',f'{sha}:{TARGET}/checksums.sha256').decode().splitlines()
    from hashlib import sha256
    for line in root:
        wanted,path=line.split('  ',1)
        data=git('show',f'{sha}:{TARGET}/{path}')
        if sha256(data).hexdigest()!=wanted:
            raise ValueError(f'remote manifest mismatch: {path}')
    for p in FROZEN:
        if git('rev-parse',f'{sha}:{p}')!=git('rev-parse',f'02eb010:{p}'):
            raise ValueError('protected tree changed')
    return len(root)


def publish(label, local):
    if git('diff','--cached','--name-only').strip():
        raise ValueError('prior staged work present in the dedicated worktree')
    if any(git('status','--porcelain','--',p).strip() for p in FROZEN):
        raise ValueError('protected worktree path changed')
    manifest()
    changes=git('diff','--name-only','-z')+git('ls-files','--others','--exclude-standard','-z')
    paths=sorted(set(changes.decode('utf8').rstrip('\0').split('\0'))) if changes else []
    for p in paths:
        if not (p== 'README.md' or p.startswith(TARGET+'/')):
            raise ValueError(f'unrelated worktree change: {p}')
        check(p) if p!='README.md' else None
    if paths:
        git('add','--',*paths)
        try:
            git('diff','--cached','--check')
        except subprocess.CalledProcessError:
            git('restore','--staged','--',*paths)
            raise
        git('commit','-m',label)
    head=git('rev-parse','HEAD').decode().strip()
    receipt=dict(local_commit=head,sync='pending',retry='git push origin HEAD:refs/heads/main')
    try:
        current=remote()
        git('fetch','--no-tags','origin',ROOT)
        if current!=head:
            git('merge-base','--is-ancestor',current,head)
            git('push','origin',f'HEAD:{ROOT}')
        if remote()!=head:
            raise ValueError('remote advanced or failed publication')
        git('fetch','--no-tags','origin',ROOT)
        if git('rev-parse','FETCH_HEAD').decode().strip()!=head:
            raise ValueError('fetched remote differs')
        receipt.update(remote_commit=head,sync='verified',files=verify('FETCH_HEAD'))
    except (ValueError,subprocess.SubprocessError) as exc:
        receipt['reason']=f'{type(exc).__name__}: local results retained; inspect Git access or concurrent change'
    dump(local/'remote-receipt.json',receipt)
    print(receipt,flush=True)
    return receipt
