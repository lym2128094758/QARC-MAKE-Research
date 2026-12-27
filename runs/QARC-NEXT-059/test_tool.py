"""Regression fixture isolated from all true tasks, mappings and votes."""
from pathlib import Path
import sys,tempfile,json
H=Path(__file__).resolve().parent;sys.path.insert(0,str(H/'tool'))
from review import Store,CHOICES,consensus
import launch
def attempt(fn,*args):
 try:fn(*args)
 except ValueError:return
 raise AssertionError('expected rejection')
def check():
 rows=[dict(token=str(i),dataset='fake',u='fixture',q=i,direct_label='') for i in range(5)]
 with tempfile.TemporaryDirectory() as t:
  f=Path(t)/'dummy.sqlite';s=Store(f,rows)
  attempt(s.login,'C','CHK','temp-only')
  s.login('A','TESTA','temp-only');s.save('0','1','fixture')
  attempt(s.save,'0','1','locked');s.db.close();s=Store(f,rows);s.login('A','TESTA','temp-only');assert len(s.pending()[0])==4
  for k,v in enumerate('0?XD',1):s.save(str(k),v,'fixture')
  attempt(s.login,'B','TESTA','temp-only');s.login('B','TESTB','temp-only')
  for k,v in enumerate('11?DX'):s.save(str(k),v,'fixture')
  s.login('C','TESTC','temp-only');assert set(s.pending()[0])==set('1234')
  for k,v in enumerate('0?1D',1):s.save(str(k),v,'fixture')
  s.export(Path(t));assert not s.pending()[0];assert consensus(s.pairs()['0'])=='1';s.db.close()
 print('PASS isolated synthetic UI records only: resume, five choices, role segregation, nonbinary disputes, adjudication and export')
def original():
 sys.path.insert(0,str(H.parent/'QARC-NEXT-049'))
 from engine import bounds,G,N
 forms=launch.get('private-forms.json')
 for i,r in enumerate(forms[:50]):
  g=i//5
  assert r['method']==G[g]['group']
  lo,hi=bounds(r['beta'])[g]
  a=r['constant']+sum(min(v) for v in r['terms'].values());b=r['constant']+sum(max(v) for v in r['terms'].values())
  assert (lo,hi)==(4*a,4*b) and N[g]==r['scale']
 need=json.loads((H.parent/'QARC-NEXT-052/label-need.json').read_bytes())
 for r in forms[50:]:
  param=need['old601/'+r['method'][2:]]
  assert param['lo']==(r['constant']-len(r['terms']))/r['scale'] and param['hi']==(r['constant']+len(r['terms']))/r['scale']
 print('PASS 53 baseline endpoints versus 049 and 052; no live database opened')
if __name__=='__main__':check();original()