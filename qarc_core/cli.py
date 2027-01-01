from .vision import *
import argparse
def main():
 a=argparse.ArgumentParser()
 a.add_argument('input',type=Path);a.add_argument('output',type=Path)
 a.add_argument('--mode',choices=MODES);a.add_argument('--budget',type=int);a.add_argument('--config',type=Path)
 a.add_argument('--resume',action='store_true');v=a.parse_args()
 conf=json.loads(v.config.read_bytes()) if v.config else {}
 m=v.mode or conf.get('mode','up');b=v.budget if v.budget is not None else conf.get('budget',8)
 p=v.input;out=v.output
 if p.resolve()==out.resolve():raise ValueError('input and output must differ')
 out.parent.mkdir(parents=True,exist_ok=True)
 def save(f,z):
  tmp=f.with_suffix('.partial');tmp.write_text(json.dumps(z,ensure_ascii=False,allow_nan=False),encoding='utf8');tmp.replace(f)
 if p.is_dir():
  out.mkdir(exist_ok=True);fail=0;files=sorted(f for f in p.iterdir() if f.suffix.lower() in ('.jpg','.jpeg','.png','.webp'))
  if not files:raise ValueError('no supported images')
  for f in files:
   dest=out/(f.name+'.json');key=hashlib.sha256(f.read_bytes()+str((m,b)).encode()+b''.join((H/q).read_bytes() for q in ['axis.json','risk.json','engine.py','vision.py'])).hexdigest()
   if v.resume and dest.exists():
    try:
     if json.loads(dest.read_bytes()).get('key')==key:continue
    except ValueError:pass
   try:save(dest,dict(predict(f,m,b),key=key))
   except Exception as e:fail+=1;save(dest,dict(status='ERROR',error=str(e)))
  print('files',len(files),'failed',fail)
  if fail:raise SystemExit(1)
 elif p.suffix in ('.gz','.npz','.json'):save(out,list(matrix(p,m,b)))
 else:
  r=predict(p,m,b);save(out,r);print(r['status'],len(r['changed']),r['timing_ms'])
