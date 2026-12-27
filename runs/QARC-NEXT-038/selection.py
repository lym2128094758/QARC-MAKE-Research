"""Separate observed cohort arithmetic from mechanisms. Fit mapping held fixed."""
from pathlib import Path
import csv,json,gzip,numpy as np,collections
H=Path(__file__).resolve().parent
with gzip.open(H/'paired.csv.gz','rt') as f:a=list(csv.DictReader(f))
def stat(num,den):
 p=num/den;z=1.95996398454;v=1+z*z/den;c=(p+z*z/(2*den))/v;d=z*np.sqrt((p*(1-p)+z*z/(4*den))/den)/v
 return [num,den,p,c-d,c+d]
x=collections.defaultdict(lambda:np.zeros(4,dtype=int));q={}
for r in a:
 i=0 if r['source']=='id-matched' else 2;v=x[r['key']];v[i:i+2]=[int(r['K']),int(r['D'])]
z=np.array(list(x.values()));t=z.sum(0);obs=t[0]/t[1]-t[2]/t[3]
for tag,p in [('A0ID',0),('V4',2)]:q[tag]=stat(t[p],t[p+1])
rng=np.random.default_rng(38041);theta=[]
for _ in range(40):
 sums=z[rng.integers(0,len(z),size=(100,len(z)))].sum(1)
 theta.extend(sums[:,0]/sums[:,1]-sums[:,2]/sums[:,3])
q.update(N_image_clusters=len(z),conditional_delta=obs,seed=38041,cluster_interval=np.percentile(theta,[2.5,97.5]).tolist(),scope='Descriptive paired-ID bootstrap with 4000 whole-cluster draws. Fixed fitted transform. Not random assignment or design-based inference.')
print(q);(H/'effect.json').write_text(json.dumps(q,indent=2,default=lambda z:z.item()))
