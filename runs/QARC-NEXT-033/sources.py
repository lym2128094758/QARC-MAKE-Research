"""Fetch only public validation annotation tables, never images or official test annotations."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
import json, subprocess, os, datetime, time, sys, zipfile
HERE=Path(__file__).resolve().parent
A=Path(os.environ.get('QARC_ASSETS','E:/QARC-Research-Assets'))
P=A/'QARC-032-042/private'
O='https://storage.googleapis.com/openimages/'
AUX={'oi5names':O+'v5/class-descriptions-boxable.csv','oi7names':O+'v7/oidv7-class-descriptions-boxable.csv','oi5fullhuman':O+'v5/validation-annotations-human-imagelabels.csv'}
URL={'oi7point':O+'v7/oidv7-val-annotations-point-labels.csv', 'oi7human':O+'v7/oidv7-val-annotations-human-imagelabels.csv', 'oi4human':O+'2018_04/validation/validation-annotations-human-imagelabels.csv',
     'oi4box':O+'2018_04/validation/validation-annotations-bbox.csv',
     'oi5human':O+'v5/validation-annotations-human-imagelabels-boxable.csv',
     'oi5box':O+'v5/validation-annotations-bbox.csv',
     'oi5mask':O+'v5/validation-annotations-object-segmentation.csv',
     'lvis':['https://dl.fbaipublicfiles.com/LVIS/lvis_v1_val.json.zip','https://s3-us-west-2.amazonaws.com/dl.fbaipublicfiles.com/LVIS/lvis_v1_val.json.zip']}
def digest(path):
    with path.open('rb') as f:return file_digest(f,'sha256').hexdigest()
def fetch(name):
    out=P/(name+('.zip' if name=='lvis' else '.csv'))
    tmp=out.with_suffix('.part')
    src=(URL|AUX)[name]
    for url in ([src] if isinstance(src,str) else src):
        t=time.time()
        if out.exists():return
        p=subprocess.run(['curl','-fLSs','--retry','2','--max-time','220','--connect-timeout','15','--write-out','%{http_code}',url,'-o',str(tmp)],capture_output=True)
        ok=False
        if not p.returncode:
            if name=='lvis':
                ok=zipfile.is_zipfile(tmp) and 'lvis_v1_val.json' in zipfile.ZipFile(tmp).namelist()
            else:
                with tmp.open('rb') as f:ok=(b'imageid' in f.readline(256).lower()) if not name.endswith('names') else True
        receipt=dict(name=name,url=url,utc=datetime.datetime.now(datetime.UTC).isoformat(),seconds=round(time.time()-t,3),http=p.stdout.decode(errors='replace'),code=p.returncode,accepted=ok)
        lock=HERE/f'fetch-{name}.jsonl'
        if ok and lock.exists():
            pinned=[json.loads(s)['sha256'] for s in lock.read_text().splitlines() if json.loads(s)['accepted']]
            if pinned and digest(tmp)!=pinned[0]:raise ValueError('Changed remote source: '+name)
        if ok:
            tmp.replace(out);receipt.update(bytes=out.stat().st_size,sha256=digest(out))
        with (HERE/f'fetch-{name}.jsonl').open('a',encoding='utf8') as f:print(json.dumps(receipt),file=f)
        print(name,receipt.get('http'),ok,flush=True)
        if ok:return
if __name__=='__main__':
    P.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(3) as pool:list(pool.map(fetch,URL|AUX))
