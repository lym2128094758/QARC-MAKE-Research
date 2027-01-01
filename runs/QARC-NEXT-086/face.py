"""Classify singleton optimal faces by exact forced equalities, or exhibit a distinct mixture."""
import json,csv,gzip,time,collections
from pathlib import Path
from fractions import Fraction as F
import numpy as np
from scipy.optimize import linprog
H=Path(__file__).resolve().parent;R=H.parent
def rank(rows,n):
    B={}
    for row in rows:
        z=list(map(F,row))
        for j in range(n):
            if not z[j]:continue
            if j in B:
                z=[u-z[j]*v for u,v in zip(z,B[j])]
            else:
                B[j]=[x/z[j] for x in z];break
    return len(B)
def calc(a,k,cert):
    m=len(a);mat=[[(i^j).bit_count() for j in a] for i in a]
    q=[F(0)]*m;p=q.copy()
    for i,x,y in zip(cert['pool'],cert['p'],cert['q']):q[a.index(i)]=F(y);p[a.index(i)]=F(x)
    value=k*F(cert['bounds'][-1][0]);Q=[sum(b*w for b,w in zip(t,q)) for t in mat]
    assert min(Q)==value and max(sum(b*w for b,w in zip(t,p)) for t in mat)==value
    eq=[[1]*m]+[t for t,w in zip(mat,q) if w]+[[int(i==j) for i in range(m)] for j,x in enumerate(Q) if x>value]
    h=rank(eq,m);rec=dict(forced_rank=h,m=m,p=list(map(str,p)),q=list(map(str,q)),value=str(value/k))
    if h==m:return dict(rec,status='unique')
    bounds=[]
    for j in range(m):
        for sign in (-1,1):
            u=linprog([sign*int(i==j) for i in range(m)],A_ub=mat,b_ub=[float(value)]*m,A_eq=[[1]*m],b_eq=[1])
            assert u.success
            if abs(u.x[j]-float(p[j]))<1e-8:
                y=[F(-float(x)).limit_denominator(10**6) for x in u.ineqlin.marginals]
                v=min(sign*int(j==i)+sum(z*t for z,t in zip(y,col)) for i,col in enumerate(mat))
                assert min(y)>=0 and v-sum(y)*value==sign*p[j]
                bounds.append([j,sign,list(map(str,y)),str(v)])
                continue
            alt=[F(float(x)).limit_denominator(10**6) for x in u.x]
            if min(alt)>=0 and sum(alt)==1 and p!=alt and max(sum(b*w for b,w in zip(t,alt)) for t in mat)==value:
                return dict(rec,status='multiple',alternative=list(map(str,alt)))
    return dict(rec,status='unique' if len(bounds)==2*m else 'unresolved',bounds=bounds)
def main():
    result={};cnt=collections.Counter()
    with gzip.open(R/'QARC-NEXT-088/certificates.jsonl.gz') as f,(R/'QARC-NEXT-075/rows.csv').open() as z:
        for line,row in zip(f,csv.DictReader(z),strict=True):
            c=json.loads(line);g=row['game'];a=list(map(int,g.split(':')[1].split('.')))
            if g not in result:result[g]=calc(a,c['k'],c)
            cnt[result[g]['status']]+=1
    print('games',collections.Counter(r['status'] for r in result.values()),'rows',cnt)
    (H/'faces.json').write_text(json.dumps(result,separators=(',',':'))+'\n')
    # Extremal ordinal sums: an h-chain followed by a w-element antichain.
    with (H/'sharp.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['h','w','queries','actions','uniform_lower','optimal','gap_lower'])
        for z in [2,3,4,6,8,12,16]:
            h=z*z;size=h+z;n=h+(1<<z);u=F(h*(h-1)//2+h*(1<<z)+z*(1<<(z-1)),n*size)
            w.writerow([h,z,2*size,n,u,F(1,2),u-F(1,2)])
if __name__=='__main__':main()
