"""Paired affine tests with explicit physical domains and reciprocal witnesses."""
import argparse
from collections import Counter,defaultdict
import itertools
import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from shared import LOCK,P4,RUN,SCALE,TAUS,audit_pick,digest,dump,inputs,marginal,paired,paired_draws,read_rows,save_rows,seed_for,top4
from diagnose import maximum_fixed

UNIT=2*SCALE
SHIFT=SCALE//2
EPS=SCALE//10


def bounds(s,q,edit,tau,lo,hi):
    lower=np.maximum(lo,s-tau)
    upper=np.minimum(hi,s+tau)
    fixed=list(set(q)-set(edit))
    lower[fixed]=upper[fixed]=s[fixed]
    lower[list(edit)],upper[list(edit)]=lo,hi
    return lower,upper


def witness(g,lower,upper,epsilon):
    y=upper.copy()
    for p,c in g.layers:
        np.minimum.at(y,c,y[p]+epsilon)
    return y if np.all(y>=lower) else None


def verify(g,z,lower,upper,epsilon):
    return bool(z is not None and np.all((z>=lower)&(z<=upper)) and np.all(z[g.ec]-z[g.ep]<=epsilon))


class Physical:
    def __init__(self,graph,s,dist,epsilon,tau,lo,hi):
        self.g,self.s,self.eps,self.tau,self.lo,self.hi=graph,s,epsilon,tau,lo,hi
        gaps=s[graph.c]-s[graph.p]-dist
        active=gaps>0
        self.p,self.c,self.gap=graph.p[active],graph.c[active],gaps[active]
        self.half=list(zip(self.p[self.gap>tau].tolist(),self.c[self.gap>tau].tolist()))
        self.hard=list(zip(self.p[self.gap>2*tau].tolist(),self.c[self.gap>2*tau].tolist()))

    def l0(self,query,need_witness=True):
        q=set(query)
        if any(a not in q and b not in q for a,b in self.hard):
            return None,[],None
        forced={x for a,b in self.half for x,y in ((a,b),(b,a)) if x in q and y not in q}
        conflicts={(int(a),int(b)) for a,b in zip(self.p,self.c) if a in q and b in q}
        action=sorted(q-maximum_fixed(q-forced,conflicts))
        if not need_witness:
            return len(action),action,None
        lo,hi=bounds(self.s,q,action,self.tau,self.lo,self.hi)
        z=witness(self.g,lo,hi,self.eps)
        if not verify(self.g,z,lo,hi,self.eps) or sorted(q.intersection(np.flatnonzero(z!=self.s)))!=action:
            raise ArithmeticError("physical L0 witness or changed set failed")
        return len(action),action,z

    def a2(self,q):
        fixed=np.zeros(self.g.n,dtype=np.int8)
        fixed[q]=1
        free=2-fixed[self.p]-fixed[self.c]
        if np.any(free==0):
            return None
        return int((self.gap*(3-free)).max(initial=0))

    def check_radius(self,q,r):
        if r is None:
            return
        lo,hi=bounds(self.s*2,q,(),r,self.lo*2,self.hi*2)
        y=witness(self.g,lo,hi,self.eps*2)
        if not verify(self.g,y,lo,hi,self.eps*2):
            raise ArithmeticError("physical A optimum is not feasible")
        if r>0:
            lo,hi=bounds(self.s*2,q,(),r-1,self.lo*2,self.hi*2)
            if witness(self.g,lo,hi,self.eps*2) is not None:
                raise ArithmeticError("one sub-grid unit below A is feasible")


def enumeration(g,s,q,tau,epsilon,lo,hi):
    """Independent least feasible solution by reverse propagation on raw edges."""
    for n in range(len(q)+1):
        for e in itertools.combinations(q,n):
            low,up=bounds(s,q,e,tau,lo,hi)
            for p in reversed(g.reference.order):
                for c,_ in g.reference.outgoing[p]:
                    low[p]=max(low[p],low[c]-epsilon)
            if np.all(low<=up):
                return n
    return None


def l1_lp(g,s,q,tau,epsilon,lo,hi):
    """Reference LP, using the physical interval including slack-variable bounds."""
    n,k=g.n,len(q)
    lower,upper=bounds(s,q,q,tau,lo,hi)
    rows=[];cols=[];values=[];rhs=[]

    def inequality(cs,terms,r):
        row=len(rhs)
        for c,v in zip(cs,terms):
            rows.append(row);cols.append(c);values.append(v)
        rhs.append(r/UNIT)

    for a,b in zip(g.ep,g.ec):
        inequality((a,b),(-1,1),epsilon)
    for i,j in enumerate(q):
        inequality((j,n+i),(1,-1),s[j])
        inequality((j,n+i),(-1,-1),-s[j])
    A=coo_matrix((values,(rows,cols)),shape=(len(rhs),n+k)).tocsc()
    result=linprog([0.]*n+[1.]*k,A_ub=A,b_ub=rhs,
                   bounds=list(zip(lower/UNIT,upper/UNIT))+[(0,(hi-lo)/UNIT)]*k,
                   method="highs-ds",options={"time_limit":3.0})
    return dict(status=int(result.status),objective=float(result.fun) if result.success else None)


def prior_rows(n4,name,m,t):
    fname=f"{m}-{name}-fixed_vit-tau{t}.jsonl.gz"
    path=n4/"calibration-full"/fname
    if digest(path)!=LOCK["prior_mapping_hashes"][fname]["sha256"]:
        raise ValueError(f"previous paired rows differ {fname}")
    return sorted(read_rows(path),key=lambda r:r["i"])


def one(graph,s,q,tau,lane):
    original=s*2
    y=s+SHIFT
    synchronized=lane=="sync"
    scale=1 if synchronized else 2
    lo,hi=(SHIFT,SHIFT+SCALE) if synchronized else (0,UNIT)
    engine=Physical(graph,y,graph.d*scale,EPS*scale,tau*scale,lo,hi)
    cost,edit,w=engine.l0(q)
    a2=engine.a2(q)
    engine.check_radius(q,a2)
    singles=[engine.l0([v],False)[0] for v in q]
    original_z=None
    if synchronized and w is not None:
        back=(w-SHIFT)*2
        bounds0=bounds(original,q,edit,2*tau,0,UNIT)
        z0=witness(graph,*bounds0,2*EPS)
        if not verify(graph,back,*bounds0,2*EPS) or not verify(graph,z0,*bounds0,2*EPS):
            raise ArithmeticError("inverse affine witness failed")
        forward=SHIFT+z0//2
        if np.any(z0%2) or not verify(graph,forward,*bounds(y,q,edit,tau,lo,hi),EPS):
            raise ArithmeticError("forward affine witness failed")
        original_z=[int(back[v]) for v in q]
    return dict(l0=cost,edits=edit,single=singles,a2=a2,a_no_query_component=False,witness_back_query=original_z,
                physical_epsilon=engine.eps,physical_tau=engine.tau,physical_lower=lo,physical_upper=hi)


def contrast(new,base,draws):
    return dict(**marginal(new),paired=paired(new,draws,base))


def run(data,n3,n4,out,smoke):
    start=time.perf_counter()
    out.mkdir(parents=True,exist_ok=False)
    g,ids,scores,_,raw,receipt=inputs(data,n3)
    dump(out/"inputs.json",receipt)
    size=16 if smoke else len(ids)
    fixed=top4(g,raw["vit"]["scores"]).tolist()
    draws=paired_draws(range(size))
    cells,checks,failures=[],[],[]
    for m in LOCK["affine"]["models"]:
        for t,tau in enumerate(TAUS):
            base=prior_rows(n4,"crossfit",m,t)[:size]
            rows=defaultdict(list)
            for i,r in enumerate(base):
                q=fixed[i]
                if r["id"]!=ids[i] or r["i"]!=i or q!=r["q"]:
                    raise ValueError("frozen graph score/query axes disagree")
                for lane in ("sync","fixed"):
                    case=dict(id=ids[i],i=i,model=m,t=t,q=q,k=4,status="evaluated",antichain=r["antichain"])
                    result=one(g,scores[m][i],q,tau,lane)
                    if lane=="sync" and (result["l0"],result["single"],result["a2"])!=(r["l0"],r["single"],r["a2"]):
                        failures.append(dict(case,prior=r,transformed=result))
                    rows[lane].append(dict(case,**result))
            for lane in rows:
                path=out/f"{m}-tau{t}-{lane}.jsonl.gz"
                save_rows(path,rows[lane])
                view=contrast(rows[lane],base,draws)
                view["A"]["mean"]=None if view["A"]["mean"] is None else view["A"]["mean"]/2
                view["A"]["units"]="physical scores"
                cells.append(dict(model=m,t=t,tau=float(LOCK["affine"]["tau"][t]),lane=lane,
                                  rows_sha256=digest(path),reference=marginal(base),**view))
                for r in audit_pick(rows[lane],3 if smoke else 8,("affine",m,t,lane)):
                    s=scores[m][r["i"]]
                    q=r["q"]
                    eps,T,lo,hi=(r[f"physical_{key}"] for key in ("epsilon","tau","lower","upper"))
                    independent=enumeration(g,s+SHIFT,q,T,eps,lo,hi)
                    audit=dict(model=m,t=t,lane=lane,id=r["id"],L0=independent,expected=r["l0"])
                    if independent!=r["l0"]:
                        failures.append(dict(audit,error="independent enumeration mismatch"))
                    if lane=="sync" and sum(x.get("lp") is not None and x["model"]==m and x["t"]==t for x in checks)<3:
                        before=l1_lp(g,s*2,q,tau*2,EPS*2,0,UNIT)
                        after=l1_lp(g,s+SHIFT,q,tau,EPS,SHIFT,SHIFT+SCALE)
                        audit["lp"]={"source":before,"synchronized":after,"source_thresholds":[.15,.30],
                                     "synchronized_thresholds":[.075,.15]}
                        if before["status"]!=after["status"] or (before["status"]==0 and abs(before["objective"]/2-after["objective"])>1e-8):
                            failures.append(dict(audit,error="full physical L1 reference differs"))
                    checks.append(audit)
            print(f"affine {m} tau={LOCK['affine']['tau'][t]}: {size} images, {len(failures)} unresolved mismatches",flush=True)
    dump(out/"summary.json",dict(cells=cells,checks=checks,failures=failures,seconds=time.perf_counter()-start))
    if failures:
        raise ArithmeticError("unexplained affine discrepancies retained; withhold equivalence claim")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for flag in ("data","n3","n4","out"):
        p.add_argument(f"--{flag}",type=Path,required=True)
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args();run(a.data,a.n3,a.n4,a.out,a.smoke)
