"""Data access and deterministic replay gates. New evidence lives only beside this script."""
import sys,time,itertools
from pathlib import Path
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent))
from audit16 import (H,E,V,A,R,SCALE,EPS,TAU,T,Dag,raw,old,load,token,table,rows,read,
                     dump,dump_rows,csv_out,grid,expit,np,co,sha,bound,check,tops)
from io11 import DELTA
def bind():
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    f=bound(H/'SHA256SUMS','8694169f6fb56493be2f68b14ecb8772e71287990e5ad149943b36c8a7ddcff6')
    for line in f.read_text(encoding='utf8').splitlines():
        code,path=line.split('  ',1)
        bound(H/path,code)
    check()
    print('Verified original 016 evidence and input snapshot. Scale',SCALE,flush=True)
def pack(ds,m):
    if ds=='old601':
        ids,axis,edges,s=old(m)
        return ids,axis,edges,s,None,None
    ids,axis,edges,data,fixed,meta=load({'common':'OI','coco':'COCO','audio':'FSD'}[ds],m)
    if ds=='coco':
        cfg=next(b['calibration'] for b in read(V/'visual-run-index.json')['runs']
                 if b['dataset']==ds and b['model']==m)
        s=grid(expit((data['cos']-cfg['fit_mu'])/cfg['fit_sd']))
    else:
        s=meta['grid']
    alt=grid(expit(data['logits'])) if ds=='common' and m=='siglip' else None
    return ids,axis,edges,s,fixed,alt
def fail(name,where):
    p=OUT/(name+'-failure.json')
    if not p.exists():
        dump(p,where)
    raise ArithmeticError(name+' mismatch: '+str(where)[:280])
