"""Independent original-edge replay, integer envelopes and semantic truth games."""
import numpy as np
from scipy.optimize import linprog
import csv,json,gzip,hashlib,sys,io,functools,itertools,time
from fractions import Fraction as F
from pathlib import Path
from graphlib import TopologicalSorter
from collections import Counter,defaultdict
D=Path(__file__).resolve().parent; R=D.parent
S=25*2**40; T=S//5; E=S//10
if not __debug__:raise RuntimeError("verification requires assertions")
def emit(name,data):
    p=D/name
    if name.endswith('.csv'):
        f=io.StringIO(newline='');w=csv.DictWriter(f,list(data[0]),lineterminator='\n');w.writeheader();w.writerows(data);data=f.getvalue().encode()
    elif name.endswith('.gz'):data=gzip.compress(b''.join((json.dumps(x,separators=(',',':'))+'\n').encode() for x in data),mtime=0)
    else:data=(json.dumps(data,indent=1)+'\n').encode()
    if '--check' in sys.argv:
        if name.endswith('.gz'):assert gzip.decompress(data)==gzip.decompress(p.read_bytes()),name
        elif name.endswith('.json'):assert json.loads(data)==json.loads(p.read_bytes()),name
        else:assert p.read_bytes().replace(b'\r\n',b'\n')==data,name
    else:p.write_bytes(data)

@functools.cache
def roles(k):
    return sorted(((r,e) for r in range(1<<k) for e in range(1<<k) if not e&r),key=lambda re:(re[1].bit_count(),re))
def edge_order(n,edges):
    before={i:set() for i in range(n)}
    for a,b in edges:before[b].add(a)
    topo=list(TopologicalSorter(before).static_order())
    return [(a,b) for b in reversed(topo) for a in sorted(before[b])]
def raw(scores,query,edges):
    """Minimum background values extended upwards on original edges. Return one least-edit witness per feasible R."""
    s=np.asarray(scores,dtype='int64')
    k=len(query); states=roles(k)
    lo=np.repeat(np.maximum(s[:,None]-T,0),len(states),axis=1)
    hi=np.repeat(np.minimum(s[:,None]+T,S),len(states),axis=1)
    rr,ee=np.array(states).T
    for j,x in enumerate(query):
        fixed=((rr|ee)&(1<<j))==0
        lo[x,fixed]=hi[x,fixed]=s[x]
        free=(ee&(1<<j))!=0
        lo[x,free]=0;hi[x,free]=S
    for a,b in edges:np.maximum(lo[a],lo[b]-E,out=lo[a])
    ok=np.all(lo<=hi,axis=0)
    witness={}
    for l in np.flatnonzero(ok):
        r,e=states[l]
        if r not in witness:witness[r]=(e,l)
    assert (1<<k)-1 in witness and witness[(1<<k)-1][0]==0
    return witness,lo
def minimizers(w,b):
    feasible=[r for r,(e,_) in w.items() if e.bit_count()<=b]
    t=min(map(int.bit_count,feasible))
    return tuple(sorted(a for a in feasible if a.bit_count()==t))

@functools.cache
def semantic(A,k):
    # Truth bit=1: should keep. Loss counts incorrect binary decisions.
    C=[[sum(((r>>j)&1)==((y>>j)&1) for j in range(k)) for r in A] for y in range(1<<k)]
    H=np.array([[l-min(row) for l in row] for row in C],dtype='int64')
    m=len(A)
    sol=linprog([0]*m+[1],A_ub=np.column_stack([H,-np.ones(len(H))]),b_ub=np.zeros(len(H)),A_eq=[[1]*m+[0]],b_eq=[1],bounds=[(0,None)]*m+[(None,None)])
    assert sol.success
    p=[F(float(x)).limit_denominator(10**6) for x in sol.x[:-1]]
    q={i:F(-float(x)).limit_denominator(10**6) for i,x in enumerate(sol.ineqlin.marginals) if x<-1e-10}
    assert sum(p)==sum(q.values())==1 and min(p)>=0 and min(q.values())>=0
    upper=max(sum(int(l)*v for l,v in zip(row,p)) for row in H)
    lower=min(sum(int(H[y,j])*v for y,v in q.items()) for j in range(m))
    assert upper==lower
    unif=F(int(max(H.sum(axis=1))),m*k)
    return dict(A=A,k=k,p=list(map(str,p)),q={str(i):str(v) for i,v in q.items()},u=str(unif),opt=str(upper/k),gap=str(unif-upper/k))
@functools.cache
def shape(A,k):
    varied=[i for i in range(k) if len({(a>>i)&1 for a in A})>1]
    n=len(varied);full=(1<<n)-1
    def forms():
        for perm in itertools.permutations(varied):
            b=[sum(1<<j for j,i in enumerate(perm) if a>>i&1) for a in A]
            if b[0].bit_count()*2<=n:yield tuple(sorted(b))
            if b[0].bit_count()*2>=n:yield tuple(sorted(x^full for x in b))
    return n,'.'.join(map(str,min(forms())))
def run():
    rows=[];manifest=[];games={};counts=defaultdict(list);records=[];examples=[];by_image=defaultdict(set)
    for stage in ('045','050'):
        src=R/('QARC-NEXT-'+stage)
        graphs=json.loads((src/'graphs.json').read_bytes())
        order={ax:edge_order(len(ids),edges) for ax,(ids,edges) in graphs.items()}
        for i,v in enumerate(map(json.loads,gzip.open(src/'contracts.gz'))):
            s=v['s'];ax=v['axis'];ids,edges=graphs[ax]
            rank=sorted(range(len(s)),key=lambda x:(-s[x],ids[x]))
            assert len(ids)==len(s) and min(s)>=0 and max(s)<=S
            ref=f'{stage}-{i}'
            manifest.append(dict(ref=ref,axis=ax,cohort=v['group'],model=v['model'],scores_sha256=hashlib.sha256(json.dumps(s,separators=(',',':')).encode()).hexdigest(),top6='.'.join(map(str,rank[:6]))))
            for k in [5,6]:
                q=rank[:k];w,lo=raw(s,q,order[ax]);full=(1<<k)-1
                fixed_mask=sum(1<<j for j in range(k) if w[full^(1<<j)][0]==0)
                records.append(dict(ref=ref,k=k,q=q,feasible={str(r):e for r,(e,l) in sorted(w.items())}))
                for b in range(4):
                    singleton=sum(1<<j for j in range(k) if w[full^(1<<j)][0].bit_count()<=b)
                    A=minimizers(w,b);n,code=shape(A,k);g=semantic(A,k)
                    gid=f"{k}:"+'.'.join(map(str,A));games[gid]=g
                    diff=F(g['gap']);r=A[0].bit_count()
                    d=[sum((x>>j)&1 for x in A) for j in range(k)]
                    eq=len({sum(d[j] for j in range(k) if x>>j&1) for x in A})==1
                    row=dict(ref=ref,axis=ax,model=v['model'],cohort=v['group'],k=k,b=b,r=r,n=n,m=len(A),shape=code,game=gid,fixed_mask=fixed_mask,singleton_mask=singleton,hidden=int(singleton==full and r>0),uniform=g['u'],optimal=g['opt'],gap=g['gap'],constant=int(eq))
                    rows.append(row)
                    for key in [(k,'ALL','ALL','ALL','ALL'),(k,ax,v['model'],v['group'],b),(k,'ALL','ALL','ALL',b),(k,'shape',n,code,'ALL')]:
                        counts[key].append(row);by_image[key].add((stage,v['key']))
                        if diff:by_image[key+('affected',)].add((stage,v['key']))
                    if diff or not eq and n==6:
                        # Full background witness is deterministically rebuilt from source; archive all incident query values and its checksum.
                        out=[]
                        for a in A:
                            e,l=w[a];x=lo[:,l].tolist()
                            assert all(x[j]-x[h]<=E for h,j in edges)
                            out.append(dict(mask=a,edit=e,scores=[x[j] for j in q],full_sha256=hashlib.sha256(json.dumps(x,separators=(',',':')).encode()).hexdigest()))
                        examples.append(dict(row=row,q=q,s=[s[j] for j in q],witness=out))
            if i%100==0:print(stage,i,'rows',len(rows),flush=True)
    summary=[]
    for key,rr in counts.items():
        k,ax,model,group,b=key
        gaps=[F(x['gap']) for x in rr]
        summary.append(dict(k=k,axis=ax,model_or_n=model,cohort_or_shape=group,b=b,rows=len(rr),vectors=len(set(x['ref'] for x in rr)),image_keys=len(by_image[key]),multiple=sum(x['m']>1 for x in rr),n5=sum(x['n']==5 for x in rr),n6=sum(x['n']==6 for x in rr),fail=sum(d>0 for d in gaps),affected_vectors=len(set(x['ref'] for x in rr if F(x['gap']))),affected_keys=len(by_image[key+('affected',)]),s_diff_opt=sum(not x['constant'] and not F(x['gap']) for x in rr),singleton_all=sum(x['singleton_mask']==(1<<k)-1 for x in rr),hidden=sum(x['hidden'] for x in rr),mean_gap=str(sum(gaps)/len(gaps)),max_gap=str(max(gaps))))
    print([x for x in summary if x['axis']=='ALL' and x['b']=='ALL'])
    emit('summary.csv',summary);emit('rows.csv',rows);emit('vectors.csv',manifest);emit('games.json',games);emit('roles.jsonl.gz',records);emit('examples.jsonl.gz',examples)
if __name__=='__main__':run()
