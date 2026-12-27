"""All GUI and database checks are isolated and removed on exit. No user labels."""
from pathlib import Path
import sys,hashlib,sqlite3,csv,tempfile,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
from review49 import Active,D,Viewer,tk,inputs,checksum,priority,sign,bounds,G,N
from PIL import Image
def reject(f):
 try:f()
 except ValueError:return
 raise AssertionError('unsafe action accepted')
def run():
 data,keys=inputs()
 for r in data:
  assert checksum(Path(r['file']))==r['sha256']
  with Image.open(r['file']) as f:f.verify()
 with tempfile.TemporaryDirectory(dir=D) as name:
  dest=Path(name);db=dest/'test.db';a=Active(db);b=Active(db)
  reject(lambda:a.login('C','arb','sample'))
  a.login('A','A49','sample');reject(lambda:b.login('B','A49','sample'));b.login('B','B49','sample')
  initial=b.pending()[0];k=a.pending()[0][0]
  a.save(k,'1','simulation');assert b.pending()[0]==initial
  reject(lambda:a.save(k,'0','simulation'));a.db.close()
  a=Active(db);reject(lambda:a.login('A','A49','invalid'));a.login('A','A49','sample');assert len(a.pending()[0])==29
  a_ans={k:'1'}
  for j,token in enumerate(a.pending()[0]):
   a_ans[token]=str(j%2);a.save(token,a_ans[token],'simulation')
  assert a.report(dest)['paired_binary_resolved']==0
  for j,token in enumerate(initial):
   v=a_ans[token] if j>2 else ('?','X',str(1-int(a_ans[token])))[j]
   b.save(token,v,'simulation')
   if j==5:assert a.report(dest)['paired_binary_resolved']==3
  c=Active(db);c.login('C','C49','sample');pending,n=c.pending()
  assert n==3 and a.report(dest)['paired_binary_resolved']==27
  for j,token in enumerate(pending):c.save(token,['0','1','?'][j],'simulation')
  x=c.report(dest)
  assert x['paired_binary_resolved']==29 and x['unresolved']==1 and x['disagreements']==3 and x['uncertain_or_unreadable']==2 and abs(x['agreement_4']-.9)<1e-12
  decisions={a.loc[k]:int(v) for k,v in a_ans.items() if k not in pending}
  decisions.update({a.loc[pending[0]]:0,a.loc[pending[1]]:1})
  j=a.loc[pending[-1]]
  for bta in [.25,.5,1,2,4]:
   final=[bounds(bta,decisions|{j:y}) for y in (0,1)]
   for g,(l,h) in enumerate(bounds(bta,decisions)):
    assert (l,h)==(min(z[g][0] for z in final),max(z[g][1] for z in final))
  assert len(list(csv.DictReader((dest/'paired-bounds.csv').open())))==50
  for z in (a,b,c):z.db.close()
  root=tk.Tk();root.withdraw();s=Active(dest/'gui.db');app=Viewer(root,s)
  app.name.insert(0,'GUI');app.pin.insert(0,'sample');app.start();root.update_idletasks()
  app.paint(1.25);app.paint(.8);app.paint(0)
  app.choice.set('?');app.why.insert('1.0','simulation');app.submit()
  assert len(s.pending()[0])==29
  s.db.close();root.destroy()
 print('PASS isolated simulation only: 30 real tasks, all source images verified, Tk zoom/save, resume, no cross-reader schedule leakage, arbitration gating, paired updates, unresolved bounds and export. No live votes generated or opened.')
if __name__=='__main__':run()
