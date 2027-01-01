from pathlib import Path
import json,csv,sys,hashlib,time,subprocess,os,shutil
H=Path(__file__).resolve().parent;root=H.parents[1];sys.path.insert(0,str(root))
import numpy as np
from qarc_core.vision import *
from qarc_core.study import read,data,stage
from tempfile import TemporaryDirectory
with TemporaryDirectory() as td:
 p=Path(td)/'real.npz';z=read(93);s=[v for i,v,y in data(z)][:4]
 np.savez(p,scores=s,edges=z['edges'])
 a=list(matrix(p,'selective',8));assert len(a)==4
 for r,v in zip(a,s):
  assert r['changed']==solve(v,z['edges'],8,'selective')['changed']
  assert len(r['changed'])<=8
 np.savez(p,scores=s,mids=['invalid'])
 try:list(matrix(p,'up',8))
 except ValueError:pass
 else:raise AssertionError
 print('NPZ real batch PASS and misaligned axis rejected')
q=list(csv.DictReader((stage(117)/'visual-queue.csv').open()))
assert len(set(r['image_id'] for r in q))==511
assert all(r['dataset'].endswith('validation') for r in q)
blind=json.load(gzip.open(stage(117)/'blind.json.gz'))
assert all(not r['known'] for r in blind['rows'])
for r,t in zip(read(117)['rows'],blind['rows'],strict=True):
 assert r['s']==t['s'] and r['rank']==t['rank']
assert all(k not in solve.__code__.co_varnames[:solve.__code__.co_argcount] for k in ['known','labels','truth'])
print('blind scores and evaluation scores identical')
