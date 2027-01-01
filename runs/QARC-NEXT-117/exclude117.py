"""Reconstruct NEXT-117 history exclusion and validate the frozen queue."""
from pathlib import Path
import csv,json,hashlib,numpy as np
import os
ROOT=Path(os.getenv('QARC_ASSETS','E:/QARC-Research-Assets'));D=Path(__file__).resolve().parent
used=set(); audit=[]
def add(path,kind):
 z=json.loads(path.read_text(encoding='utf-8'));ids={x.get('id') for x in z if isinstance(x,dict) and x.get('id')};used.update(ids);audit.append({'source':str(path),'kind':kind,'count':len(ids),'status':'read'})
add(ROOT/'QARC-044-055/oi/plan.json','plan');add(ROOT/'NEXT081/093/plan.json','plan')
same=ROOT/'QARC-056-065/same-id';ids={p.stem for p in same.glob('*.jpg')};used.update(ids);audit.append({'source':str(same),'kind':'same-id','count':len(ids),'status':'read'})
over=D.parent/'QARC-NEXT-054/audit/overlap.csv'
for row in csv.DictReader(over.open(encoding='utf-8-sig')):
 if row['source']!='oi':continue
 rel=row['table'];cand=[ROOT/rel] if (ROOT/rel).is_file() else []
 assert '007' not in rel
 if not cand:audit.append({'source':rel,'kind':'npz','count':0,'status':'missing'});continue
 p=cand[0]
 with np.load(p,allow_pickle=False) as z: ids={str(x) for x in z['ids']}
 used.update(ids);audit.append({'source':rel,'resolved':str(p),'kind':'npz','count':len(ids),'status':'read','sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
q=json.loads((D/'visual-lock.json').read_text(encoding='utf-8'));queue=list(csv.DictReader((D/'visual-queue.csv').open(encoding='utf-8')))
assert q['history_exclusion_complete'] and len(queue)==511
assert not used & {r['image_id'] for r in queue}
assert sum(x['status']=='missing' for x in audit)==0
print(json.dumps({'historical_unique':len(used),'sources':len(audit),'valid_queue':len(queue),'PASS':True}))
