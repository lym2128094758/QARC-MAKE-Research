"""Freeze-check repository, model and environment provenance and examine supervised training overlap."""
import argparse
import csv
from datetime import datetime,timezone
from hashlib import sha256
from io import TextIOWrapper
from pathlib import Path
import platform
import re
import subprocess
import sys
import tarfile
from time import perf_counter

from io11 import BASE,UPSTREAM,bound,digest,dump,e,git,read,table

AUTHORS=('START_HERE.md','paper-MAKE-E-L0/NEXT_AUTHOR_HANDOFF_20261223.md',
         'paper-MAKE-E-L0/working-v2/Experiment-Plan-v2.md','paper-MAKE-E-L0/working-v2/README.md',
         'paper-MAKE-E-L0/Paper-Scope.md','paper-MAKE-E-L0/Revision-Risk-Audit-zh.md')
LOCKS={
    '4e4fe24dbb3c9fdd90a748e70464107a96ff5c56':('visual-freeze.json','audio-selection.json','authorization.json'),
    'fd2ec9b':('visual-count-note.json',),
    '98992d5e425eeaa6d55f7d99ae9d3ceb39562148':('secondary-freeze.json',),
    'df955672996305342b9f1f45b6cdc81ddb2779e8':('audio-dedup-policy.json',),
    '51268850a31df53243f73ffda54d9628434f1aaf':('m5-freeze.json',),
    '9f38a84897e280ed20c0e79efd123ed13784bc50':('audio-freeze.json',),
}
FLICKR=re.compile(r'flickr\.com/photos/[^/]+/(\d+)')


def init(repo,assets,upstream,out):
    import matplotlib,numpy,scipy

    if git(repo,'rev-parse','HEAD').decode().strip()!=BASE or git(repo,'status','--porcelain').strip():
        raise ValueError('source worktree failed clean detached base check')
    upstream_boxes={}
    for p in AUTHORS:
        content=git(upstream,'show',f'{UPSTREAM}:{p}')
        upstream_boxes[p]=dict(bytes=len(content),content_sha256=sha256(content).hexdigest())
    protected={}
    for path in ('runs/QARC-NEXT-007','paper'):
        protected[path]=git(repo,'rev-parse',f'{BASE}:{path}').decode().strip()
    ordered=[]
    for ref,names in LOCKS.items():
        subprocess.run(['git','-C',str(repo),'merge-base','--is-ancestor',ref,BASE],check=True)
        time=git(repo,'show','-s','--format=%cI',ref).decode().strip()
        ordered.append(dict(ref=git(repo,'rev-parse',ref).decode().strip(),git_timestamp=time,files={
            n:sha256(git(repo,'show',f'{ref}:runs/QARC-NEXT-010/{n}')).hexdigest() for n in names}))
    pub=e(repo,'010')
    raw_hashes={f.name:dict(sha256=digest(f),bytes=f.stat().st_size) for f in sorted(pub.glob('*')) if f.is_file()}
    local=assets/'QARC-NEXT-010'
    from datetime import datetime
    peek={}
    for rel in ('resnet-old/summary.json','coco-siglip-analysis/summary.json','common-vit-matrix/summary.json',
                'audio-acquisition.json','audio-admission-final.json','audio-scored/fit-0000.json',
                'audio-scored/first-100-gate.json','audio-scored/eval-0100.json','m6/summary.json'):
        p=local/rel
        peek[rel]=dict(local_mtime_utc=datetime.fromtimestamp(p.stat().st_mtime,timezone.utc).isoformat(),
                       sha256=digest(p))
    env=dict(platform=platform.platform(),python=platform.python_version(),numpy=numpy.__version__,scipy=scipy.__version__,
             matplotlib=matplotlib.__version__,python_executable=sys.executable,
             dependencies=subprocess.check_output([sys.executable,'-I','-m','pip','freeze','--all'],text=True).splitlines(),
             isolated_sites=[str(Path(f.__file__).parent) for f in (numpy,scipy,matplotlib)])
    manifest=pub/'audio-groups.json'
    blob=git(repo,'show',f'{BASE}:{manifest.relative_to(repo).as_posix()}')
    expected=read(pub.parent/'audio-freeze.json')['admitted_manifest_sha256']
    if sha256(blob).hexdigest()!=expected or blob!=manifest.read_bytes().replace(b'\r\n',b'\n'):
        raise ValueError('published audio admission canonical hash mismatch')
    cohort=read(manifest)
    groups={k:{field:len({r[field] for r in cohort[k]}) for field in ('id','group','uploader','sha256','pcm_sha256')}
            for k in ('fit','eval')}
    metadata={}
    for key in groups['fit']:
        same=set(r[key] for r in cohort['fit'])&set(r[key] for r in cohort['eval'])
        metadata[key]=len(same)
    record=dict(utc=datetime.now(timezone.utc).isoformat(),analysis_source_commit=BASE,upstream_pin=UPSTREAM,
                clean_tree='detached, clean',upstream_files=upstream_boxes,protected_tree_oids=protected,
                published_input_sha256=raw_hashes,lock_graph=ordered,local_receipts=peek,environment=env,
                chrono_limit='git ancestry and signed-content links plus local file timestamps, not independent clock attestation; development ResNet acquisition and audio admission authorized separately',
                audio_manifest_sha256=expected,git_blob_sha256=sha256(blob).hexdigest(),
                clean_checkout_manifest_sha256=digest(manifest),checkout_crlf_translation=(manifest.read_bytes()!=blob),
                audio_unique_units=groups,audio_fit_eval_overlap=metadata,
                official_test='tree identity only; no per-image rows, image bytes, annotated labels or score matrices')
    dump(out/'A0.json',record)
    print('A0 verified',len(raw_hashes),'published artifacts and',len(ordered),'protocol commits',flush=True)


def train(repo,assets,out):
    start=perf_counter()
    evidence=e(repo,'009')
    previous=read(evidence/'supervised-train-overlap.json')
    archive=bound(assets/'QARC-NEXT-009/oidv2-images.tar.gz',previous['archive_sha256'])
    path=bound(assets/'public-rebuild-v1/papers/validation-images-with-rotation.full.csv',previous['metadata_sha256'])
    old={r['ImageID'] for r in table(e(repo,'002')/'images.csv')}
    fit={r['id'] for r in table(e(repo,'005')/'holdout-full-validation-manifest.csv')}
    if (len(old),len(fit))!=(3000,1000) or old&fit:
        raise ValueError('visual analysis and fit are not distinct')
    def key(url):
        match=FLICKR.search(url)
        return match.group(1) if match else ''
    wanted={r['ImageID']:(r['OriginalMD5'],r['OriginalURL'],key(r['OriginalLandingURL'])) for r in table(path)
            if r['ImageID'] in old or r['ImageID'] in fit}
    lookup=[set(wanted),*[{r[index] for r in wanted.values()}-{''} for index in range(3)]]
    match=[set() for _ in range(4)]
    n=0
    with tarfile.open(archive,'r:gz') as storage:
        meta=storage.next()
        if meta.name!='2017_07/train/images.csv':
            raise ValueError('do not read another split member')
        with TextIOWrapper(storage.extractfile(meta),encoding='utf8',newline='') as text:
            entries=csv.reader(text)
            fields=next(entries)
            i,subset,m,u,f=[fields.index(k) for k in ('ImageID','Subset','OriginalMD5','OriginalURL','OriginalLandingURL')]
            for row in entries:
                if row[subset]!='train':
                    raise ValueError('non-train record in allowed V2 source')
                v=(row[i],row[m],row[u],key(row[f]))
                for vtype,value in enumerate(v):
                    if value in lookup[vtype]:
                        match[vtype].add(value)
                n+=1
    outcome={}
    for name,ids in [('old_validation',old),('independent_fit_validation',fit)]:
        counts={norm:sum((k,*wanted[k])[j] in match[j] for k in ids)
                for j,norm in enumerate(('id','OriginalMD5','OriginalURL','flickr_photo_id'))}
        if counts!=previous[name]['overlap_counts'] or n!=previous['scanned_v2_train_rows']:
            raise ValueError('independent source-training overlap did not reproduce')
        outcome[name]=counts
    dump(out/'training-source-replay.json',dict(rows=n,overlaps=outcome,
       unknown='decoded train near duplicates; CLIP, SigLIP and AST complete training media overlap',
       release_sha256=digest(archive),input_sha256=digest(path),wall_seconds=perf_counter()-start))
    print('V2 supervised train metadata independently scanned',n,outcome,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('repo','assets','upstream','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--train',action='store_true')
    a=p.parse_args()
    if a.train:
        train(a.repo,a.assets,a.out)
    else:
        init(a.repo,a.assets,a.upstream,a.out)
