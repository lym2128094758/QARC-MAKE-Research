"""Replay historical 50 draws, never resample these. New ranks coupled by cohort ID. No private keys."""
import json,hashlib,gzip,csv,collections,itertools,time,sys
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent; R=H.parent
S=25*2**40; det=('exact','lowest','violation')
def path(n,f):return R/f'QARC-NEXT-{n:03}'/f
def get(p):return json.loads(p.read_bytes())
def read(p):
 with gzip.open(p) as g:yield from map(json.loads,g)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def mask(v):return sum(1<<i for i,b in enumerate(v) if not b)
def signature(axis,model,b,q,x):return axis,model,b,tuple(q),tuple(x)
def inputs():
 source={}
 for n,f in [(34,'positions.jsonl.gz'),(43,'positions.jsonl.gz'),(45,'graphs.json'),(45,'decisions.gz'),(50,'decisions.gz'),(50,'graphs.json'),(51,'rn-events.gz'),(51,'siglip-events.gz'),(51,'oidv2-events.gz'),(60,'plan.json')]:
  p=path(n,f);source[p.relative_to(R).as_posix()]=digest(p)
 return source
def prefix(order,ok):
 m=0
 for j in order:
  if m in ok:return m
  m|=1<<j
 assert m in ok;return m
def generate():
 graphs=get(path(45,'graphs.json'));assert graphs==get(path(50,'graphs.json'))
 refs={}
 for r in read(path(34,'positions.jsonl.gz')):
  a,m,b=r['g'].split('/')
  k=signature('old601' if a=='old' else a,m,int(b),r['q'],[round(v*S) for v in r['s']])
  assert k not in refs
  refs[k]=(r['y'],r['ret'],r['pred'])
 assert len(refs)==756
 for r in read(path(43,'positions.jsonl.gz')):
  k=(r['key'],r['b']);assert k not in refs
  refs[k]=(r['labels'],r['methods'],None)
 assert len(refs)==918
 for n,f,model in [(45,'decisions.gz',None),(50,'decisions.gz',None),*[(51,m+'-events.gz',m) for m in ('rn','siglip','oidv2')]]:
  for z in read(path(n,f)):
   g=z.get('group','A');m=model or z['model'];a=z.get('axis','coco' if z.get('ds')=='coco' else 'old601')
   family=z.get('family','own');b=z.get('b',1);cal=z.get('cal','z');q=z['q'];key=z['key']
   y=z['y'];x=z['x'] if 'x' in z else [z.get('scores',z.get('s'))[j] for j in q]
   names=[graphs[a][0][j] for j in q]
   assert len(set(names))==4 and set(y)<={-1,0,1}
   mm={k:[z['act'][k]] for k in det};ok={int(m):v for m,v in z['edits'].items()}
   assert 0 not in ok and 15 in ok
   namesort=sorted(range(4),key=names.__getitem__)
   mm['uniform24']=[prefix(order,ok) for order in itertools.permutations(range(4))]
   assert mm['uniform24']==z['draws']
   pred=None;origin='archived'
   if n==45:
    labels,keep,pred=refs.pop(signature(a,m,b,q,x) if g=='historic' else (key,b))
    assert y==labels and all(mm[k]==list(map(mask,keep[k])) for k in det)
    assert sorted(mm['uniform24'])==sorted(map(mask,keep['uniform24']))
    mm['random50']=list(map(mask,keep['random50']))
   else:
    origin='060_generated'
    seed=int.from_bytes(hashlib.sha256(('060:20261226:'+('coco' if a=='coco' else 'oi')+':'+key).encode()).digest()[:8],'big')
    rng=np.random.Generator(np.random.PCG64(seed))
    mm['random50']=[prefix(order.tolist(),ok) for order in [rng.permutation(namesort) for _ in range(50)]]
   assert len(mm['random50'])==50 and set(mm['random50'])<=set(mm['uniform24'])
   values={}
   for rm in set(itertools.chain.from_iterable(mm.values())):
    j,s=ok[rm]
    values[rm]=[None if rm>>i&1 else s if i==j else x[i] for i in range(4)]
    assert all(v is None or 0<=v<=S for v in values[rm])
   if pred:
    for k,w in pred.items():
     for rm,v in zip(mm[k],w,strict=True):
      assert values[rm]==[None if vv<0 else round(vv*S) for vv in v],(key,k,v,values[rm])
   yield dict(cell='/'.join(map(str,[n,g,a,m,cal,family,b])),key=key,origin=origin,names=names,x=x,y=y,withdrawals=mm,display=values)
 assert not refs
def main():
 t=time.time();pin=inputs();check='--check' in sys.argv
 records=list(generate());assert len(records)==3127
 print('visual rows',len(records),'cells',len(set(r['cell'] for r in records)),collections.Counter(z['origin'] for z in records))
 p=H/'trace.jsonl.gz'
 if check:
  assert get(H/'sources.json')==pin
  for r,tgt in zip(records,read(p),strict=True):assert json.loads(json.dumps(r))==tgt
 else:
  with gzip.GzipFile(str(p),'wb',mtime=0) as g:
   for r in records:g.write((json.dumps(r,separators=(',',':'))+'\n').encode())
  (H/'sources.json').write_text(json.dumps(pin,indent=1),encoding='utf8')
 print('verified',digest(p),time.time()-t)
if __name__=='__main__':main()
