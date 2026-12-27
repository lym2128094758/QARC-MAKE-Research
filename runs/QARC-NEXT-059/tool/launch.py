"""Standalone administrator and reader entry. Never opens earlier vote stores."""
from pathlib import Path
import sys,os,json,tempfile,hashlib,tkinter as tk
sys.path.insert(0,str(Path(__file__).resolve().parent))
from review import GUIDE,Store,consensus,CHOICES,writecsv
from blind import Viewer
from PIL import Image
D=Path(os.getenv('QARC_ASSETS','E:/QARC-Research-Assets'))/'QARC-056-065/labels'
def get(f):return json.loads((D/f).read_bytes())
def setup():
 data=get('blind-input.json');GUIDE.clear();GUIDE.update(data['guide'])
 assert len(data['tasks'])==373 and len(GUIDE)==153
 return data['tasks']
def export(store,out):
 out.mkdir(exist_ok=True);summary=store.export(out)
 votes={k:int(v) for k,pair in store.pairs().items() if (v:=consensus(pair) or pair.get('C','')) in ('0','1')}
 forms=get('private-forms.json');results=[]
 for r in forms:
  lo=hi=r['constant'];n=0
  for k,v in r['terms'].items():
   assert k in store.tasks
   if k in votes:lo+=v[votes[k]];hi+=v[votes[k]]
   else:lo+=min(v);hi+=max(v);n+=1
  results.append([r['method'],r['beta'],r['scale'],n,lo/r['scale'],hi/r['scale']])
 writecsv(out/'intervals-private.csv',['group','beta','denominator','unresolved','lo','hi'],results)
 summary.update(binary=len(votes),remaining_binary=len(store.tasks)-len(votes),scope='interim consensus and adjudicated binary only; reviewed.csv is gated on both seats complete')
 (out/'summary-private.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
 return results
def verify():
 data=setup();seen=set()
 for r in data:
  for n,h in [('file','sha256'),('aux','aux_sha')]:
   if n not in r:continue
   p=Path(r[n]);assert hashlib.sha256(p.read_bytes()).hexdigest()==r[h]
   if p in seen:continue
   seen.add(p)
   with Image.open(p) as im:im.load()
 with tempfile.TemporaryDirectory(dir=D) as t:
  t=Path(t);s=Store(t/'temp.db',data);assert len(s.tasks)==373 and len(CHOICES)==5
  root=tk.Tk();root.withdraw();v=Viewer(root,s);v.name.insert(0,'TMP-UI');v.pin.insert(0,'TEMP-UI-ONLY');v.start();root.update()
  x=next(r for r in data if r.get('rotation'));v.current=x['token'];v.show_picture();w,h=v.img.size;v.swap();root.update()
  assert v.img.width>w and v.img.height>h and not s.ready()
  v.paint(-1);root.update();root.destroy()
  forms=export(s,t)
  assert len(forms)==53 and sum(int(row[3]) for row in forms[-3:])==353
  assert not s.db.execute('SELECT 1 FROM votes').fetchone();s.db.close()
  print('PASS',len(data),'tasks',len(seen),'files',len(forms),'intervals; hidden sign-in, original and rotated auxiliary toggled; zero votes')
def main(mode):
 if mode=='Verify':return verify()
 if mode not in ('Annotate','Export'):raise ValueError(mode)
 f=D/'review059.sqlite'
 if mode=='Export' and not f.exists():raise SystemExit('尚无记录')
 s=Store(f,setup())
 try:
  if mode=='Export':print('已导出',len(export(s,D/'results-private')),'组区间，保存在本机数据盘。')
  else:
   root=tk.Tk();Viewer(root,s);root.mainloop()
 finally:s.db.close()
if __name__=='__main__':main(sys.argv[1] if len(sys.argv)>1 else 'Annotate')