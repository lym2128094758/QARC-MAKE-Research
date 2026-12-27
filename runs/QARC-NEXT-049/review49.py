"""Blind UI extension. Never opens, modifies or imports a legacy vote database."""
from pathlib import Path
import json,os,hashlib,sys,csv,tempfile,math
H=Path(__file__).resolve().parent
REPO=Path(os.environ.get('QARC_REPO','E:/QARC-MAKE-Research'))
sys.path[:0]=[str(H),str(REPO/'runs/QARC-NEXT-033')]
from engine import *
from review import load,subset,Store,consensus,agreement,writecsv,P as PRIVATE
from blind import Viewer
import tkinter as tk
D=PRIVATE.parent.parent/'QARC-044-055/active'
def checksum(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def inputs():
 data=load();tasks=subset(data)
 pins=read('build.json')['sha256']
 for p in [PRIVATE/'crosswalk.json',PRIVATE/'extended.csv',H/'problem.json',H/'plan.json',REPO/'runs/QARC-NEXT-034/positions.jsonl.gz']:
  if checksum(p)!=pins[p.name] and not (p.parent==H and hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest()==pins[p.name]):raise RuntimeError('输入改变，请管理员检查数据和软件版本。')
 keys=sorted(tasks,key=lambda t:hashlib.sha256(('QARC-049-order'+t).encode()).hexdigest())
 assert len(keys)==30 and keys==json.loads((D/'key.json').read_bytes())
 return data,keys
class Active(Store):
 def __init__(self,path):
  data,keys=inputs()
  super().__init__(path,data);self.keys=keys;self.loc={k:i for i,k in enumerate(keys)}
  self.ps=planners(1)
 def pending(self):
  raw,n=super().pending()
  if not raw:return [],n
  # Each role ranks with its own locked replies only. Never condition on the other reader's votes.
  fixed={self.loc[t]:int(y) for t,y in self.db.execute("SELECT task,choice FROM votes WHERE role=? AND choice IN ('0','1')",(self.role,))}
  best={j for p in self.ps for j in p.recommend(fixed)}
  bd=bounds(1,fixed)
  def weight(k):
   j=self.loc[k];gain=sum(abs(c)/N[g] for g,c in enumerate(V[j]) if sign(*bd[g]) is None)
   return (j not in best,-gain,hashlib.sha256((self.role+k).encode()).digest())
  return sorted(raw,key=weight),n
 def report(self,folder):
  # Publish to the local custodian only. A singleton, dispute or inconclusive adjudication is unknown.
  result=self.export(folder)
  fixed={};pairs=self.pairs()
  for k,r in pairs.items():
   y=consensus(r) or r.get('C','')
   if y in ('0','1'):fixed[self.loc[k]]=int(y)
  result.update(paired_binary_resolved=len(fixed),unresolved=len(T)-len(fixed))
  measures=[]
  for b in PLAN['cost_beta']:
   for g,(l,h) in enumerate(bounds(b,fixed)):
    measures.append([b,G[g]['group'],l/(4*N[g]),h/(4*N[g]),(h-l)/(4*N[g]),sign(l,h)])
  writecsv(folder/'paired-bounds.csv',['beta','group','lo','hi','width','sign'],measures)
  order=priority(fixed)
  writecsv(folder/'priority-private.csv',['priority','token','stage'],[[i+1,self.keys[j],'requires_adjudication' if len(pairs[self.keys[j]])>=2 else 'pending'] for i,j in enumerate(order)])
  result['signed_all_at_1']=all(sign(l,h)!=None for l,h in bounds(1,fixed))
  result['width_le_001_at_1']=all(h-l<=.01*4*N[g] for g,(l,h) in enumerate(bounds(1,fixed)))
  result['note']='paired-bounds includes interim two-reader consensus; legacy-style reviewed.csv uses full-round gate. Unknown stays unknown.'
  (folder/'summary-private.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
  return result
def main(mode):
 D.mkdir(parents=True,exist_ok=True)
 if mode=='Verify':
  from tests49 import run
  return run()
 db=D/'review-049.sqlite'
 if mode=='Export' and not db.exists():raise SystemExit('新库尚无记录，未创建数据库。')
 s=Active(db)
 try:
  if mode=='Annotate':
   root=tk.Tk();Viewer(root,s);root.mainloop()
  elif mode=='Export':print(json.dumps(s.report(D),ensure_ascii=False,indent=2))
  else:raise ValueError('unknown command')
 finally:s.db.close()
if __name__=='__main__':main(sys.argv[1] if len(sys.argv)>1 else 'Annotate')
