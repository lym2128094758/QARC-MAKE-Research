"""Preserved readers and a commit binding for NEXT-010 protocols."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
REPO = RUNS.parent
for n in ('009','003','006','007B'):
    sys.path.insert(0,str(RUNS/f'QARC-NEXT-{n}'))
from audit_common import digest,dump,evidence,gz_rows,load,oi_taxonomy,read_csv,write_csv

BASE='b6d23d5'
TAUS=('0.15','0.20','0.30')
SCALE=25*(1<<40)


def bound(name, ref):
    path=HERE/name
    raw=subprocess.check_output(['git','show',f'{ref}:runs/QARC-NEXT-010/{name}'],cwd=REPO)
    if sha256(raw).hexdigest()!=digest(path):
        raise ValueError(f'{name} differs from Git freeze {ref}')
    subprocess.run(['git','merge-base','--is-ancestor',ref,'HEAD'],cwd=REPO,check=True)
    return json.loads(raw)


def checked(path, expected):
    if digest(path)!=expected:
        raise ValueError(f'input fingerprint mismatch: {path}')
    return path


def freeze_check():
    subprocess.run(['git','diff','--exit-code',BASE,'--','runs/QARC-NEXT-007','paper'],cwd=REPO,check=True)
