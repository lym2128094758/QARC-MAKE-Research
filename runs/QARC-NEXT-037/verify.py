"""Read-only public replay of ridge by augmented least squares and direct per-edge boxes."""
from pathlib import Path
import csv,hashlib,json
import numpy as np
if not __debug__:raise RuntimeError('Do not disable assertions')
here=Path(__file__).resolve().parent
f=here/'features.npz'
doc=json.loads((here/'cohort.json').read_bytes())
assert hashlib.sha256(f.read_bytes()).hexdigest()==doc['features_sha256']
z=np.load(f)
train=z['train'];raw=z['X'];labels=z['y']
assert set(z['sensor'][train]).isdisjoint(z['sensor'][~train])
assert int(train.sum())==doc['train'] and int((~train).sum())==doc['validation']
x=(raw-raw[train].mean(0))/np.maximum(raw[train].std(0),1e-12)
x=np.column_stack((x,np.ones(len(x))))
penalty=np.eye(x.shape[1])[:-1]
predict=[]
for y in labels.T:
    use=train&np.isfinite(y)
    b=np.linalg.lstsq(np.vstack([x[use],penalty]),np.r_[y[use],np.zeros(len(penalty))],rcond=None)[0]
    predict.append(x[~train]@b)
raw_pred=np.stack(predict,1)
error=float(np.max(np.abs(raw_pred-np.load(here/'raw_validation_scores.npy'))))
assert error<1e-10
pred=np.clip(raw_pred,0,1)
axis=doc['axis']
edges=[(axis.index(a),axis.index(b)) for a,b in doc['edges']]
assert {a for a,b in edges}.isdisjoint(b for a,b in edges)
rows=list(csv.DictReader((here/'records.csv').open()))
assert len(rows)==len(pred)*3
edits={};used=set()
for r in rows:
    i=int(r['row_index']);t=float(r['tau'])
    score=pred[i]
    Q=sorted(range(len(axis)),key=lambda j:(-round(score[j]*(1<<40)),axis[j]))[:4]
    assert [axis[j] for j in Q]==r['query'].split()
    def ok(q,free):
        def lo(j):return 0 if j==free else score[j] if j in q else max(score[j]-t,0)
        def hi(j):return 1 if j==free else score[j] if j in q else min(score[j]+t,1)
        return all(lo(b)<=hi(a)+.1+1e-12 for a,b in edges)
    d=all(ok([j],j) for j in Q)
    k=d and not any(ok(Q,j) for j in Q)
    assert (d,k)==(bool(int(r['D'])),bool(int(r['K'])))
    if not ok(Q,None):edits[t]=edits.get(t,0)+1
    used.update(Q)
print('PASS augmented-lstsq max discrepancy',error,'replayed rows',len(rows),'unique queried nodes',len(used),'need at least one edit',edits)
print('Sensor-disjoint. Validation verified',int(z['verified'][~train].sum()),'of',len(pred))
