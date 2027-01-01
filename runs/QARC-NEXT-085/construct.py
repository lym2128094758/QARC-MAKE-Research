"""Constructions only. No model or human measurements."""
from pathlib import Path
from itertools import product,combinations
import json,sys
H=Path(__file__).resolve().parent
def request(s,edges,b,eps,family,kind):
    return dict(kind=kind,scale=100,s=s,edges=edges,eps=eps,tau=20,q=list(range(len(s))),editable=list(range(len(s))),b=b,F=sorted(family))
def crown():
    graph=[(i,3+j) for i in range(3) for j in range(3) if i!=j]
    graph+=[(i,i+6) if i<3 else (i+6,i) for i in range(6)]
    F=[]
    for bits in product(range(2),repeat=6):
        r=sum(1<<(i+6*b) for i,b in enumerate(bits))
        if all(r&(1<<a|1<<b) for a,b in graph):F.append(r)
    return request([30]*3+[45]*6+[30]*3,graph,0,10,F,'DAG crown with private partners')
def switches(bits,tree):
    n=len(bits);assert n>0
    s=[80];edges=[];groups=[];total=0
    for j,strict in enumerate(bits,1):
        a=len(s);centers=list(range(a,a+j));s+=[29 if tree else 20]*j
        gain=max(n+1,total+1,3);total+=gain
        if tree:edges.extend((i,i+1) for i in range(a,a+j-1));edges.append((0,a))
        else:edges.extend((0,i) for i in centers)
        p=len(s);s+=[53]*3+[68]*3+[53]*(gain-3)
        leaves=list(range(p,len(s)))
        if tree:
            edges.extend([(p,p+3),(p,p+1),(p,p+2),(p+1,p+4),(p+2,p+5)] if strict else [(p+i,p+i+3) for i in range(3)])
            edges.extend((centers[-1],i) for i in leaves if (i==p or (not strict and i<p+3) or i>=p+6))
        else:
            edges.extend(product(centers,leaves));edges.extend((p+i,p+i+3) for i in range(3))
            if strict:edges.extend([(p,p+4),(p,p+5)])
        covers=[sum(1<<(p+i+3*v) for i,v in enumerate(z)) for z in product(range(2),repeat=3) if not strict or z[0]==0 or (z[1]==z[2]==1)]
        groups.append((centers,leaves,covers))
    out=[]
    for j,(centers,leaves,opts) in enumerate(groups,1):
        inactive=sum(1<<i for i in range(1,len(s)) if i not in centers+leaves)
        out.append(request(s,edges,j,0 if tree else 10,[inactive|r for r in opts],('tree' if tree else 'DAG')+':'+''.join(map(str,bits))))
    return out
def add_witness(case):
    s=case['s'];out=[]
    for r in case['F']:
        # Chosen block's centers are exactly the non-withdrawn low-score nodes.
        e=sum(1<<i for i,t in enumerate(s) if not (r>>i&1) and t in (20,29))
        x=[0 if e>>i&1 else max(0,v-20) if r>>i&1 else v for i,v in enumerate(s)]
        for a,b in reversed(sorted(case['edges'])):x[a]=max(x[a],x[b]-case['eps'])
        out.append([r,e,x])
    case['witnesses']=out
if __name__=='__main__':
    cases=[crown()]+[c for tree in (True,False) for bits in [(1,0,1,0),(0,1,0,1)] for c in switches(bits,tree)]
    for c in cases:add_witness(c)
    (H/'instances.json').write_text(json.dumps(cases,separators=(',',':'))+'\n')
    print('constructions',len(cases),'witnesses',sum(len(c['F']) for c in cases))


