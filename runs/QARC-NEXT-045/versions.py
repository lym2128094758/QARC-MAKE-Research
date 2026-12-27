import hashlib,numpy as np,csv,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from engine import *
A=Path('E:/QARC-Research-Assets');P=A/'QARC-032-042';old=np.load(P/'clip-v2/scores.npz')
keep={r['key']:r for r in read(H/'decisions.gz') if r['group']=='transfer043' and r['b']==1}
keys={k:i for i in old['ids'] if (k:=hashlib.sha256(('QARC-LONG-001:OI:'+i).encode()).hexdigest()[:20]) in keep}
out={};names=np.load(A/'public-rebuild-v1/predictions/vit-full/scores.npz')['names']
for version,p in [('v4',A/'public-rebuild-v1/papers/validation-annotations-human-imagelabels-boxable.csv'),('v5',P/'private/oi5human.csv'),('v7',P/'private/oi7human.csv')]:
 y={(r['ImageID'],r['LabelName']):int(float(r['Confidence'])) for r in csv.DictReader(p.open()) if r['ImageID'] in set(keys.values())}
 rows=[]
 for k,z in keep.items():
  v=[y.get((keys[k],old['mids'][j]),-1) for j in z['q']]
  if version=='v4':assert v==z['y']
  for method,m in z['act'].items():
   a=z['act']['exact'];d=[(m^w).bit_count()-(a^w).bit_count() for w in range(16) if all(t<0 or t==1-(w>>j&1) for j,t in enumerate(v))]
   rows.append(dict(key=k,method=method,names=names[z['q']].tolist(),truth=v,lo=min(d)/4,hi=max(d)/4))
 out[version]=dict(sha=sha(p),rows=rows);print(version,[(z['key'],z['method'],z['lo'],z['hi']) for z in rows if z['method'] in ('score','gap') and z['hi']<0])
dump(H/'versions.json',out)
