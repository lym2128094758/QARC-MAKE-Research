"""Record reproducible A0 inputs and verify the immutable NEXT-007 tree."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import platform
import shutil
import subprocess

from audit_common import REPO, dump

UPSTREAM = 'dfa52ae267cc1b1599f05e4836398f72c62e552c'
BASE = '51352e021707d07847d226a0f1205972efb25669'
UPSTREAM_FILES = [
    'paper-MAKE-E-L0/NEXT_AUTHOR_HANDOFF_20261223.md',
    'paper-MAKE-E-L0/working-v2/Experiment-Plan-v2.md',
    'paper-MAKE-E-L0/Revision-Risk-Audit-zh.md',
    'paper-MAKE-E-L0/Manuscript-MAKE-E-L0-zh.md',
]
RUN_FILES = [
    '001/README.md', '002/evidence/verification.json', '003/protocol.json',
    '003/evidence/full-runtime.json','003/evidence/siglip-checks-runtime.json',
    '003/evidence/repair-full-runtime.json','004/protocol.json','005/protocol.json',
    '006/protocol.json','007/evidence/prevalence.json','007B/protocol.json','008/README.md',
]


def git(path,*args):
    return subprocess.check_output(['git','-C',str(path),*args])


def main(assets, upstream, out):
    from hashlib import sha256
    import numpy
    import scipy

    tracked = {
        'formal_tree': 'runs/QARC-NEXT-007',
        'manuscript_blob': 'paper/MAKE-sections-5-6-zh.md',
    }
    freeze = {}
    for label, path in tracked.items():
        git(REPO, 'diff', '--exit-code', BASE, '--', path)
        freeze[label] = git(REPO,'rev-parse',f'{BASE}:{path}').decode().strip()
    refs = {}
    for path in UPSTREAM_FILES:
        content = git(upstream,'show',f'{UPSTREAM}:{path}')
        refs[path] = dict(bytes=len(content),sha256=sha256(content).hexdigest(),
                          blob=git(upstream,'rev-parse',f'{UPSTREAM}:{path}').decode().strip())
    receipts = [f'runs/QARC-NEXT-{name}' for name in RUN_FILES] + ['README.md','AGENTS.md','tasks/QARC-NEXT-009.md','tasks/NEXT_TASK.md']
    setup = dict(python=platform.python_version(), os=platform.platform(),numpy=numpy.__version__,scipy=scipy.__version__,
                 storage_free_bytes=shutil.disk_usage(assets).free)
    results = dict(utc=datetime.now(timezone.utc).isoformat(), independent_base=BASE, pinned_author_source=UPSTREAM,
                   upstream_read_only=True, refs=refs, freeze=freeze, source_receipts={
                       rel:dict(bytes=len(blob),sha256=sha256(blob).hexdigest())
                       for rel in receipts for blob in [git(REPO,'show',f'{BASE}:{rel}')]},
                   assets={name:dict(exists=(assets/name).is_dir(), folder=str(assets/name))
                           for name in ('public-rebuild-v1','QARC-NEXT-003','QARC-NEXT-004','QARC-NEXT-005',
                                        'QARC-NEXT-006','QARC-NEXT-007B','QARC-NEXT-008')}, environment=setup,
                   formal_access='published prevalence summary; frozen tree metadata only')
    dump(out/'A0.json',results)
    print(f'A0 verified {len(refs)} author sources and {len(receipts)} research inputs; formal tree {freeze["formal_tree"]} unchanged')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ('assets','upstream','out'):
        p.add_argument('--'+flag,type=Path,required=True)
    args=p.parse_args()
    main(args.assets,args.upstream,args.out)
