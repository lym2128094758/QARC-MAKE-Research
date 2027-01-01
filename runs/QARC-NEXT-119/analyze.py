from pathlib import Path
import json,csv,hashlib,sys,gzip,collections
H=Path(__file__).resolve().parent;sys.path.insert(0,str(H.parents[1]))
from qarc_core.study import *
z=read(117);base=read(93);assert z['edges']==base['edges'] and z['axis']==base['axis']
q={int(r['rank']):r['image_id'] for r in csv.DictReader((stage(117)/'visual-queue.csv').open())}
assert list(q)==[r['rank'] for r in z['rows']] and 328 not in q
idx={(int(r['rank']),r['mode']):r for r in csv.DictReader((stage(117)/'paired.csv').open())}
names=json.loads((ROOT/'qarc_core/axis.json').read_bytes())['names'];cases=[];curve=[];summary=[]
for i,s,y in data(z):
 r=solve(s,z['edges'],8,'selective');x=idx[i,'selective'];u=idx[i,'up']
 def net(a):return int(a['gain'])-int(a['harm'])
 if r['changed']:
  c=next(a for a in r['candidates'] if a['changed']==r['changed'])
  curve.append((-c['risk']-.05*c['cost'],i,net(x),int(x['harm']),int(x['unknown'])))
 if int(x['harm']) or int(x['after']) or net(x)!=net(u) or int(x['unknown']):
  cases.append(dict(rank=i,source_id=q[i],model='CLIP ViT-B/32',status=r['status'],before=len(r['conflicts']),after=len(r['remaining']),changes=json.dumps([(j,names[j],s[j],r['scores'][j],y.get(j)) for j in r['changed']]),gain=x['gain'],harm=x['harm'],unknown=x['unknown'],net=net(x),up_net=net(u),minimum_true_deleted=idx[i,'minimum']['deleted_true']))
for m in ('up','selective'):
 for name,rows in [('all',[v for (i,a),v in idx.items() if a==m]),('conflict',[v for (i,a),v in idx.items() if a==m and int(v['before'])]),('modified',[v for (i,a),v in idx.items() if a==m and int(v['edits'])])]:
  summary.append(dict(mode=m,scope=name,n=len(rows),net=sum(map(net,rows)),remaining_errors=sum(int(r['fp'])+int(r['fn']) for r in rows),better=sum(net(r)>0 for r in rows),worse=sum(net(r)<0 for r in rows)))
table(H/'domains.csv',summary)
table(ROOT/'research/core-breakthrough-001/09_真实失败案例数据库.csv',sorted(cases,key=lambda r:r['net']))
points=[]
for j,(v,i,g,h,u) in enumerate(sorted(curve,reverse=True)):
 a=sorted(curve,reverse=True)[:j+1];points.append(dict(n=j+1,rank=i,coverage=(j+1)/511,estimated=v,net=sum(t[2] for t in a),risk=sum(t[2]<0 for t in a)/len(a),unknown=sum(t[4] for t in a)))
table(stage(111)/'coverage.csv',points)
lines=['<svg xmlns="http://www.w3.org/2000/svg" width="880" height="530" viewBox="0 0 880 530"><rect width="880" height="530" fill="#f6f9fb"/><g font-family="Arial, sans-serif" fill="#153745"><text x="32" y="42" font-size="24" font-weight="bold">Open Images  /  511 held-out images</text><text x="32" y="72" font-size="16">Observed net corrections per image · paired 95% bootstrap intervals</text>']
for i,row in enumerate(csv.DictReader((stage(117)/'summary.csv').open())):
 y=115+43*i;l,v,h=[435+float(row['raw_'+k])*700 for k in ['lo','delta','hi']];color='#007e74' if v>=435 else '#b14421'
 lines.append(f'<text x="32" y="{y+5}">{row["mode"]}</text><path stroke="#abc1cb" d="M435 {y-21}v43"/><path stroke="{color}" stroke-width="3" d="M{l} {y}H{h}"/><circle cx="{v}" cy="{y}" r="6" fill="{color}"/><text x="780" y="{y+5}">{float(row["raw_delta"]):+.3f}</text>')
lines.append('<text x="32" y="505">Unknown labels excluded from net counts. Comparisons against raw are descriptive.</text></g></svg>')
(H/'effects.svg').write_bytes(''.join(lines).encode())
print(summary);print('ranks',[(a['rank'],a['net']) for a in cases if a['net']<a['up_net']][:6])
