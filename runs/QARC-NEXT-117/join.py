from pathlib import Path
import os,json,gzip,csv,hashlib
H=Path(__file__).resolve().parent;A=Path(os.getenv('QARC_ASSETS','E:/QARC-Research-Assets'))
src=A/'public-rebuild-v1/papers/validation-annotations-human-imagelabels-boxable.csv'
z=json.load(gzip.open(H/'blind.json.gz'));q={int(r['rank']):r['image_id'] for r in csv.DictReader((H/'visual-queue.csv').open())}
assert len(q)==len(set(q.values()))==len(z['rows'])==511 and 328 not in q
assert [r['rank'] for r in z['rows']]==list(q)
assert [z['axis'],z['edges']]==json.loads((H.parent/'QARC-NEXT-045/graphs.json').read_bytes())['old601']
lab={v:{} for v in q.values()};ix={v:j for j,v in enumerate(z['axis'])}
for a in csv.DictReader(src.open(encoding='utf-8-sig')):
 if a['ImageID'] in lab and a['LabelName'] in ix:
  y=lab[a['ImageID']];k=ix[a['LabelName']];v=float(a['Confidence']);assert v in (0,1) and y.get(k,v)==v;y[k]=int(v)
for r in z['rows']:
 assert not r['known'];r['known']=lab[q[r['rank']]]
print('validation label SHA256',hashlib.file_digest(src.open('rb'),'sha256').hexdigest(),'observed',sum(map(len,lab.values())))
b=json.dumps(z,separators=(',',':')).encode()
p=H/'visual.json.gz'
if p.exists() and p.read_bytes()!=(H/'blind.json.gz').read_bytes():assert gzip.decompress(p.read_bytes())==b
else:p.write_bytes(gzip.compress(b,mtime=0))
