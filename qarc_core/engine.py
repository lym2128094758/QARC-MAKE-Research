"""Binary closure audit. No ground-truth argument in the prediction API."""
from graphlib import TopologicalSorter
from functools import lru_cache
from pathlib import Path
import time,math,json
T=.90
@lru_cache(16)
def graph(n,E):
    parents={i:[] for i in range(n)}
    for a,b in E:
        if type(a)!=int or type(b)!=int or not(0<=a<n and 0<=b<n):raise ValueError('edge')
        parents[b].append(a)
    order=list(TopologicalSorter(parents).static_order())
    rank={a:i for i,a in enumerate(order)}
    return sorted(E,key=lambda e:rank[e[1]])
def violations(x,E):
    return [(a,b) for a,b in E if x[b] and not x[a]]
def features(s,E):
    parent=[0.]*len(s);child=parent.copy();ind=parent.copy();out=parent.copy()
    for a,b in E:
        parent[b]=max(parent[b],s[a]);child[a]=max(child[a],s[b]);ind[b]+=1;out[a]+=1
    return [(1,v, v*v,parent[i],child[i],float(ind[i]>0),float(out[i]>0),math.log1p(out[i]),float(ind[i]>1)) for i,v in enumerate(s)]
def risk(s,E,coef=None):
    if coef is None:coef=json.loads(Path(__file__).with_name('risk.json').read_text())['coef']
    return [1/(1+math.exp(-sum(a*b for a,b in zip(coef,f)))) for f in features(s,E)]
def family(x,E,B):
    # Any feasible extension of the current forced flips must resolve this edge.
    seen=set();found=[]
    def visit(d):
        if d in seen:return
        seen.add(d)
        for a,b in E:
            if (x[b]^(b in d)) and not (x[a]^(a in d)):
                if len(d)<B:
                    for j in (a,b):
                        if j not in d:visit(d|{j})
                return
        found.append(d)
    visit(frozenset())
    minimal=[]
    for d in sorted(found,key=lambda d:(len(d),sorted(d))):
        if not any(c<=d for c in minimal):minimal.append(d)
    return [sorted(d) for d in minimal]
def baseline(s,E,mode):
    x=[v>=T for v in s];y=x.copy()
    if mode in ('up','down'):
        for a,b in (reversed(E) if mode=='up' else E):
            if mode=='up':y[a]|=y[b]
            else:y[b]&=y[a]
    elif mode=='pair':
        for a,b in reversed(E):
            if y[b] and not y[a]:y[a]=(s[a]+s[b])/2>=T;y[b]=y[a]
        for a,b in E:y[b]&=y[a]
    elif mode=='onehop':
        for a,b in E:y[a]|=x[b]
    elif mode!='raw':raise ValueError(mode)
    return [i for i in range(len(s)) if x[i]!=y[i]]
def solve(scores,edges,budget=8,mode='selective',coef=None):
    start=time.perf_counter()
    s=list(map(float,scores))
    if not s or not all(math.isfinite(v) and 0<=v<=1 for v in s):raise ValueError('invalid score')
    if type(budget)!=int or not 0<=budget<=12:raise ValueError('budget must be integer 0..12')
    E=graph(len(s),tuple(map(tuple,edges)));x=[v>=T for v in s];bad=violations(x,E)
    if mode not in ('raw','up','down','pair','onehop','minimum','weighted','learned','selective'):raise ValueError(mode)
    t=time.perf_counter()
    F=family(x,E,budget) if bad else []
    u=time.perf_counter()
    p=risk(s,E,coef) if mode in ('learned','selective') and F else None
    C=[]
    for d in F:
        dist=sum(abs(s[i]-T) for i in d)
        delta=sum((2*int(x[i])-1)*(2*p[i]-1) for i in d) if p else None
        C.append(dict(changed=d,cost=len(d),distance=dist,risk=delta))
    chosen=[];status='NO_CONFLICT';reason='binary closure satisfied'
    if bad:
        status='UNRESOLVED';reason='budget insufficient'
        if mode in ('raw','up','down','onehop','pair'):
            d=baseline(s,E,mode)
            if mode=='raw':status='KEEP_ORIGINAL';reason='reference'
            elif len(d)<=budget:chosen=d;reason=mode
        elif C:
            def objective(c):
                if mode=='minimum':return c['cost']
                if mode=='weighted':return c['distance']
                return c['risk']+.05*c['cost']
            best=min(C,key=lambda c:(objective(c),c['cost'],c['changed']))
            if mode=='selective' and objective(best)>=0:
                status='DEFER_TO_HUMAN';reason='no estimated net improvement'
            else:chosen=best['changed'];reason=mode
    out=s.copy()
    for i in chosen:out[i]=math.nextafter(T,0.) if x[i] else T
    v=time.perf_counter();y=[a>=T for a in out];left=violations(y,E)
    if chosen:status='AUTO_REPAIR' if not left else 'UNRESOLVED'
    assert len(chosen)<=budget and (status!='AUTO_REPAIR' or not left)
    end=time.perf_counter()
    return dict(status=status,original=[i for i,b in enumerate(x) if b],repaired=[i for i,b in enumerate(y) if b],scores=out,changed=chosen,conflicts=bad,remaining=left,verified=not left,candidates=C,reason=reason,threshold=T,budget=budget,mode=mode,elapsed_ms=(end-start)*1000,timing_ms=dict(detect=(t-start)*1000,generate=(u-t)*1000,select=(v-u)*1000,verify=(end-v)*1000))
