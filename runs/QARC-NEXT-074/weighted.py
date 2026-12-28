"""Small mathematical instances only. Each certificate uses a truth adversary.
Loss is divided by original k (including fixed coordinates)."""
import csv, hashlib, json, random, time, platform, scipy, numpy as np
from scipy.optimize import linprog
from fractions import Fraction as F
from pathlib import Path
from itertools import combinations
from collections import Counter
H=Path(__file__).resolve().parent
if not __debug__:raise RuntimeError('assertions required')

def game(A,a,b,known=None,edges=(),allow=0,interval=False):
    k=len(a); U=(1<<k)-1; m=len(A)
    known=known or {}
    assert len(b)==k and min(a+b)>=0 and len(set(A))==m and m and max(A)<=U and min(A)>=0
    assert all(i in range(k) and v in (0,1) for i,v in known.items())
    def legal(y):
        return (all((y>>i)&1==v for i,v in known.items()) and
                sum(((y>>j)&1)>((y>>i)&1) for i,j in edges)<=allow)
    if edges:
        assert not interval
        Y=[y for y in range(U+1) if legal(y)]
        if not Y:raise ValueError('inconsistent truth constraints')
        L=np.array([[sum(a[i] if x>>i&1 and y>>i&1 else b[i] if not (x|y)>>i&1 else 0
                       for i in range(k)) for y in Y] for x in A])
        D=L-L.min(axis=0)
    else:
        # Comparator j: outside j choose positive, inside j choose negative, except fixed truths.
        # Eliminate any duplicate adversary by retaining the largest column constant.
        Z={}
        for j in A:
            y=sum(known.get(i,1-(j>>i&1))<<i for i in range(k))
            if interval:
                aa=[v//2 if j>>i&1 else v for i,v in enumerate(a)]
                bb=[v if j>>i&1 else v//2 for i,v in enumerate(b)]
            else:
                aa,bb=a,b
            h=[aa[i] if y>>i&1 else -bb[i] for i in range(k)]
            code=y+((j<<k) if interval else 0)
            vals=[sum(((x>>i&1)-(j>>i&1))*h[i] for i in range(k)) for x in A]
            Z[code]=[max(x,v) for x,v in zip(Z.get(code,vals),vals)]
        Y=list(Z);D=np.array(list(Z.values())).T
    sol=linprog([0]*m+[1],np.c_[D.T,-np.ones(len(Y))],np.zeros(len(Y)),[[1]*m+[0]],[1],
                bounds=[(0,None)]*m+[(None,None)],method='highs')
    assert sol.success
    p,q=[[F(float(x)).limit_denominator(10**6) for x in w] for w in [sol.x[:-1],-sol.ineqlin.marginals]]
    assert sum(p)==sum(q)==1 and min(p+q)>=0
    v=max(sum(w*int(z) for w,z in zip(p,col)) for col in D.T)
    assert v==min(sum(w*int(z) for w,z in zip(q,row)) for row in D)
    # For positive q, a retained comparator has to be optimal at that truth.
    return {'interval':interval,'A':A,'a':a,'b':b,'k':k,'known':known,'edges':edges,'allow':allow,
            'p':list(map(str,p)),'q':{y:str(w) for y,w in zip(Y,q) if w},
            'v':str(v/k),'u':str(F(int(max(D.sum(axis=0))),m*k))}

def canonical_five():
    # Independent input generation via incidence-column signatures for permuted vertices.
    import itertools
    pool=[sum(1<<j for j in t) for t in combinations(range(5),2)]
    reps={(1,2,4,8,16)}
    maps=[{x:sum(1<<p[i] for i in range(5) if x>>i&1) for x in pool} for p in itertools.permutations(range(5))]
    for r in range(2,11):
        for A in combinations(pool,r):
            if all(0<sum(x>>i&1 for x in A)<r for i in range(5)):
                reps.add(min(tuple(sorted(p[x] for x in A)) for p in maps))
    assert len(reps)==23
    return sorted(reps)

def main():
    t=time.perf_counter();C=Counter();rows=[]
    with (H/'events.jsonl').open('w',encoding='utf8') as out:
        def put(case,*args,**kwargs):
            row=game(*args,**kwargs)
            print(json.dumps(dict(case=case,**row),separators=(',',':')),file=out)
            C[case.split('/')[0]]+=1
            return F(row['v']),F(row['u'])
        for k in [2,3,4,5]:
            A=[1<<i for i in range(k)]
            put('heterogeneous/'+str(k),A,[3]+[1]*(k-1),[1]*k)
            put('symmetric/'+str(k),A,[3]+[1]*(k-1),[3]+[1]*(k-1))
            put('reveal/'+str(k),A,[1]*k,[1]*k,{0:1})
        for h,A in enumerate(canonical_five()):
            s=f'five/{h}/';v,u=put(s+'base',A,[1]*5,[1]*5)
            vals=[]
            for i in range(5):
                l,r=[put(s+str(i)+':'+str(y),A,[1]*5,[1]*5,{i:y})[0] for y in [0,1]]
                vals.append(max(l,r))
                assert vals[-1]<=v
            rows.append(dict(index=h,masks=' '.join(map(str,A)),uniform=str(u),risk=str(v),
                             worst_if_revealed=' '.join(map(str,vals)),best=' '.join(str(i) for i,w in enumerate(vals) if w==min(vals)),
                             guaranteed_gain=str(v-min(vals))))
        with (H/'query.csv').open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
        for seed in range(30):
            rng=random.Random(74000+seed)
            for k in range(2,7):
                r=rng.randint(1,k-1);pool=[x for x in range(1<<k) if x.bit_count()==r]
                A=sorted(rng.sample(pool,rng.randint(2,min(len(pool),9))))
                a,b=[[rng.randint(0,6) for i in range(k)] for _ in range(2)]
                edges=[(rng.randrange(j),j) for j in range(1,k)]
                s=f'random/{seed}/{k}/'
                v,u=put(s+'full',A,a,b)
                v1,_=put(s+'partial',A,a,b,{rng.randrange(k):rng.randrange(2)})
                v2,_=put(s+'closed',A,a,b,edges=edges)
                v3,_=put(s+'weak',A,a,b,edges=edges,allow=1)
                l,_=put(s+'intervalLow',A,[i//2 for i in a],[i//2 for i in b])
                assert l<=v and v1<=v and v2<=v3<=v
                for key,delta in [('info',v-v1),('strict',v-v2),('weak',v-v3),('uniform',u-v)]:
                    C[key+'_strict_gain']+=int(delta>0)
                # Cost interval with a known truth: adverse endpoints depend on comparator.
                i=rng.randrange(k)
                v4,_=put(s+'known_cost_upper',A,a,b,{i:0})
                v5,_=put(s+'known_interval',A,a,b,{i:0},interval=True)
                assert v4<=v5<=v
                C['upper_only_understates']+=int(v5>v4)
    info=dict(counts=dict(C),seeds=[74000,74029],python=platform.python_version(),scipy=scipy.__version__,
              types_with_strict_gain=sum(F(x['guaranteed_gain'])>0 for x in rows),
              sha={p.name:hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest() for p in [Path(__file__),H/'events.jsonl',H/'query.csv']},
              seconds=time.perf_counter()-t)
    (H/'summary.json').write_text(json.dumps(info,indent=2)+'\n',encoding='utf8');print(info)
if __name__=='__main__':main()
