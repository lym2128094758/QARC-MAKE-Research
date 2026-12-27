"""Descriptive score/label co-movement on the original SONYC axis. Never refits."""
from pathlib import Path
import numpy as np
import csv,json,sys
H=Path(__file__).resolve().parent
U=H.parent.parent/'QARC-NEXT-037'
if not __debug__:raise RuntimeError('enable assertions')
with np.load(U/'features.npz') as npz:
    train=npz['train'];y=npz['y'];fit_sensors=set(npz['sensor'][train]);sensors=npz['sensor'][~train];verified=npz['verified'][~train]
raw=np.load(U/'raw_validation_scores.npy')
doc=json.loads((U/'cohort.json').read_bytes())
ax=doc['axis'];edges=[(ax.index(a),ax.index(b)) for a,b in doc['edges']]
a,b=np.asarray(edges).T
z=np.clip(raw,0,1)
q=np.argsort(-z,axis=1,kind='stable')[:,:4]
Q=np.zeros_like(z,dtype=bool);Q[np.arange(len(z))[:,None],q]=1
assert not set(a)&set(b)
records=[]
def support(x,u,v):
    mask=np.isfinite(x[:,u])&np.isfinite(x[:,v])
    return [int(mask.sum()),int((x[mask,v]>x[mask,u]).sum()),int((x[mask,v]>=.5).sum())]
for i,j in edges:
    records.append(dict(parent=ax[i],child=ax[j],fit_known_reverse_positive=support(y[train],i,j),val_known_reverse_positive=support(y[~train],i,j),
        clip_corr=float(np.corrcoef(z[:,i],z[:,j])[0,1]),raw_gap=int((raw[:,j]-raw[:,i]>.1).sum()),
        clip_gap=int((z[:,j]-z[:,i]>.1).sum()),touched=int((Q[:,i]&Q[:,j]).sum())))
raw_v=raw[:,b]-raw[:,a]>.1
clip_v=z[:,b]-z[:,a]>.1
positive=z[:,b]-z[:,a]-.1
assert not np.any(clip_v&~raw_v)
g=(y>=.5).sum(1)
counts={}
for label,mask in [('train',train),('validation',~train)]:
    counts[label]=dict(median_positive=float(np.median(g[mask])),mean_positive=float(np.mean(g[mask])),
        mean_observed=float(np.mean(np.isfinite(y[mask]).sum(1))),empty=int((g[mask]==0).sum()))
out=dict(raw_violations=int(raw_v.sum()),raw_clips=int(raw_v.any(1).sum()),clip_violations=int(clip_v.sum()),
        clip_clips=int(clip_v.any(1).sum()),after_clip_max_gap=float(positive.max()),after_clip_second_max=float(np.sort(positive,axis=1)[:,-2].max()),
        classes=records,counts=counts,source='SONYC, 037 split',shared_train_validation_sensors=len(fit_sensors&set(sensors)),
        two_violation_sensors=len(set(sensors[clip_v.sum(1)>1])),verified_two_violation=int(verified[clip_v.sum(1)>1].sum()))
assert out['after_clip_max_gap']<.15
if '--check' in sys.argv:assert json.loads((H/'density.json').read_bytes())==out
else:(H/'density.json').write_text(json.dumps(out,indent=1,allow_nan=False)+'\n',encoding='utf8')
print({k:v for k,v in out.items() if k!='classes'})
