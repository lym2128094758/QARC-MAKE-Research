from pathlib import Path
import sys
H=Path(__file__).resolve().parent;sys.path.insert(0,str(H.parents[1]))
from qarc_core.study import *
z=read(93);fit=json.loads((stage(105)/'fit.json').read_bytes());out=[]
for name in ['base','jpeg50','blur1','noise4','edge_drop','budget0','budget2','budget4','budget8','power2','root','maskhalf']:
 p=H/(name+'.json.gz');v=json.load(gzip.open(p)) if p.exists() else None
 if name in ('jpeg50','blur1','noise4'):assert len(v)==96
 rows=[]
 for i,s,y in data(z):
  if not name.startswith('budget') and i>=96:break
  if v:s=[a/2**40 for a in v[i]]
  if name=='power2':s=[a*a for a in s]
  if name=='root':s=[a**.5 for a in s]
  if name=='maskhalf':y={j:a for j,a in y.items() if j%2}
  E=z['edges'] if name!='edge_drop' else [a for j,a in enumerate(z['edges']) if j%10]
  B=int(name[-1]) if name.startswith('budget') else 8
  for m in ['up','selective']:
   r=solve(s,E,B,m,fit['9']['folds'][i%5]);d=r['changed'];x=[a>=T for a in r['scores']]
   rows.append(dict(setting=name,rank=i,mode=m,edits=len(d),before=len(r['conflicts']),residual=len(violations(x,z['edges'])),**metrics(x,y,d)))
 out+=rows
table(H/'perturb.csv',out)
for name in dict.fromkeys(x['setting'] for x in out):
 for m in ['up','selective']:
  a=[x for x in out if x['setting']==name and x['mode']==m]
  print(name,m,len(a),sum(bool(x['edits']) for x in a),sum(x['gain']-x['harm'] for x in a),sum(x['harm'] for x in a),sum(bool(x['residual']) for x in a))
