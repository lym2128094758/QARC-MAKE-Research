"""Scoped paths and atomic evidence output."""
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
sys.path.insert(0,str(REPO/'runs/QARC-NEXT-011'))
from io11 import EPS, SCALE, digest, e, interval, read, rows, table, csv_out, git, bound


def serial(obj):
    return json.dumps(obj,ensure_ascii=False,allow_nan=False,sort_keys=True,separators=(',',':'))


def atomic(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.part')
    tmp.write_bytes(data)
    tmp.replace(path)


def dump(path,obj):
    atomic(path,(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode())


def dump_rows(path,values):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.part')
    with tmp.open('wb') as raw:
        with gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as stream:
            with io.TextIOWrapper(stream,encoding='utf8',newline='\n') as wrap:
                for item in values:
                    wrap.write(serial(item)+'\n')
    tmp.replace(path)


def token(dataset,i):
    return sha256(f'QARC-LONG-001:{dataset}:{i}'.encode()).hexdigest()[:20]


def rank(*parts):
    return sha256((':'.join(map(str,parts))).encode()).digest()


def abbreviated(obj):
    return sha256(serial(obj).encode()).hexdigest()
