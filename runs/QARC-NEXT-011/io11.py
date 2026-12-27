"""Readers used only by the independent NEXT-011 audit."""
import csv
import gzip
from hashlib import file_digest, sha256
import json
from pathlib import Path
import subprocess

SCALE=25*2**40
EPS=SCALE//10
TAU=(3*SCALE//20,SCALE//5,3*SCALE//10)
DELTA=(3*SCALE//20,3*SCALE//10)
T=('0.15','0.20','0.30')
SEED='20261228-next011-stratified-v1'
BASE='291c20dccf36e61989482aaa788482236e3891e1'
UPSTREAM='dfa52ae267cc1b1599f05e4836398f72c62e552c'


def digest(path):
    with path.open('rb') as file:
        return file_digest(file,'sha256').hexdigest()


def bound(path,expected):
    actual=digest(path)
    if actual!=expected:
        raise ValueError(f'SHA-256 mismatch {path}: {actual} != {expected}')
    return path


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with gzip.open(path,'rt',encoding='utf8') as stream:
        yield from map(json.loads,stream)


def table(path):
    with path.open(encoding='utf8',newline='') as stream:
        yield from csv.DictReader(stream)


def dump(path,obj):
    tmp=path.with_suffix(path.suffix+'.part')
    with tmp.open('w',encoding='utf8',newline='\n') as stream:
        json.dump(obj,stream,indent=2,allow_nan=False,ensure_ascii=False)
        stream.write('\n')
    tmp.replace(path)


def csv_out(path, records):
    records=list(records)
    columns=list(dict.fromkeys(k for r in records for k in r))
    with path.open('w',encoding='utf8',newline='') as file:
        out=csv.DictWriter(file,columns,lineterminator='\n')
        out.writeheader()
        out.writerows(records)


def e(repo,run):
    return repo/f'runs/QARC-NEXT-{run}/evidence'


def git(repo,*args):
    return subprocess.check_output(['git','-C',str(repo),*args])


def seeded(*parts):
    return sha256(':'.join([SEED,*(str(v) for v in parts)]).encode()).digest()


def interval(success,n):
    """Two-sided Wilson score interval, with exact endpoint handling."""
    if n==0:
        return None
    z=1.959963984540054
    d=n+z*z
    midpoint=(success+z*z/2)/d
    spread=z*((success*(n-success)/n+z*z/4)**0.5)/d
    return [0. if success==0 else max(0.,midpoint-spread),1. if success==n else min(1.,midpoint+spread)]
