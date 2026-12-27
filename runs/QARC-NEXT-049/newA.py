"""Local natural-cohort blind review. No model choices exposed through the viewer."""
from pathlib import Path
import sys,os,json,csv,hashlib,tempfile,collections,tkinter as tk
H=Path(__file__).resolve().parent;R=Path(os.getenv('QARC_REPO','E:/QARC-MAKE-Research'))/'runs'
sys.path.insert(0,str(R/'QARC-NEXT-033'))
from review import Store,consensus,GUIDE
from blind import Viewer
from PIL import Image
B=Path(os.getenv('QARC_ASSETS','E:/QARC-Research-Assets'))/'QARC-044-055'
D=B/'active-A'
def table(f):
 with f.open(encoding='utf-8-sig') as g:return list(csv.DictReader(g))
def tasks():
 axis=json.loads((R/'QARC-NEXT-045/graphs.json').read_bytes())['old601'][0]
 lookup={x['key']:x for x in table(R/'QARC-NEXT-050/acquisition.csv') if x['ds']=='oi' and x['group']=='A' and x['state']=='admit'}
 names={x['mid']:x for x in table(H/'glossary.csv')}
 data={};coef=collections.defaultdict(dict)
 for r in table(R/'QARC-NEXT-052/new-labels.csv'):
  if r['axis']!='old601':continue
  k=r['key'];q=int(r['node']);z=lookup[k];name=names[axis[q]]
  GUIDE[name['english']]=name['chinese']+'。仅以能辨认的实物或类别为依据。若类别边界不清、遮挡严重或翻译有歧义，请选不确定并写明理由。'
  token=hashlib.sha256(('natural-A-049:'+k+':'+axis[q]).encode()).hexdigest()
  data[token]=dict(token=token,name=name['english'],dataset='A',u=k,q=q,file=str(B/'oi'/(z['rank']+'.jpg')),sha256=z['sha256'],direct_label='')
  coef[r['rule']][token]=int(r['withdraw_diff'])
 assert len(coef['score'])==341 and len(coef['gap'])==10 and len(coef['regret'])==2
 return list(data.values()),coef
def report(s,coef,out):
 stats=s.export(out);pairs=s.pairs();known={}
 for k,v in pairs.items():
  y=consensus(v) or v.get('C','')
  if y in ('0','1'):known[k]=int(y)
 summary=json.loads((R/'QARC-NEXT-052/label-need.json').read_bytes())
 detail={}
 for method,coeff in coef.items():
  q=summary['old601/'+method];rem=set(coeff)-known.keys()
  v=q['known']+sum(a*(2*known[k]-1) for k,a in coeff.items() if k in known)
  detail[method]=dict(pending=len(rem),interval=[(v-len(rem))/1372,(v+len(rem))/1372],resolved_sign=abs(v)>len(rem) or not rem)
 (out/'intervals-private.json').write_text(json.dumps(detail,indent=1))
 return detail
def run(mode):
 data,coef=tasks()
 if mode=='Verify':
  for r in data:
   p=Path(r['file']);assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256']
   with Image.open(p) as im:im.verify()
  with tempfile.TemporaryDirectory() as t:
   s=Store(Path(t)/'test.sqlite',data)
   assert report(s,coef,Path(t))['score']['pending']==341
   root=tk.Tk();root.withdraw();Viewer(root,s);root.update();root.destroy();s.db.close()
  print('PASS local tasks',len(data),'images',len({x['u'] for x in data}),'no human votes');return
 if mode not in ['Export','Annotate']:raise ValueError(mode)
 D.mkdir(exist_ok=True);p=D/'blind-A.sqlite'
 if mode=='Export' and not p.exists():raise SystemExit('没有正式记录')
 s=Store(p,data)
 try:
  if mode=='Export':print(report(s,coef,D))
  else:root=tk.Tk();Viewer(root,s);root.mainloop()
 finally:s.db.close()
if __name__=='__main__':run(sys.argv[1])
