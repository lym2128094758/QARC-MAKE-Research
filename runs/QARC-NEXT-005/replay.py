"""Replay the genuine greedy miss and locate constraints for score-map transitions."""
import argparse
from collections import Counter
import itertools
import json
from pathlib import Path

import numpy as np

from shared import LOCK,P4,SCALE,TAUS,Scores,checked,digest,dump,inputs,paired,paired_draws,read_rows,save_rows,seed_for
from repair import greedy
from scale import prior_rows


def shortest_path(g,p,c):
    nodes=[int(p)]
    while p!=c:
        choices=[b for b,_ in g.reference.outgoing[p] if b==c or (
                 (b,c) in g.dist and g.dist[p,c]==SCALE//10+g.dist[b,c])]
        choices=[b for b in choices if g.dist[p,c]==SCALE//10+(0 if b==c else g.dist[b,c])]
        if not choices:
            raise ArithmeticError("path witness missing")
        p=min(choices,key=lambda v:g.mids[v])
        nodes.append(int(p))
    return [g.mids[v] for v in nodes]


def pair_evidence(g,s,p,c,tau,q,edited):
    p,c=int(p),int(c)
    low=max(0,int(s[c])-tau) if c not in q else (0 if c in edited else int(s[c]))
    high=min(SCALE,int(s[p])+tau) if p not in q else (SCALE if p in edited else int(s[p]))
    d=int(g.dist[p,c])
    return dict(path=shortest_path(g,p,c),a=g.mids[p],b=g.mids[c],
         component=int(g.components[p]),source_score=int(s[p])/SCALE,target_score=int(s[c])/SCALE,
         allowed_path_difference=d/SCALE, raw_signed_gap=(int(s[c]-s[p])-d)/SCALE,
         source_upper=high/SCALE,target_lower=low/SCALE,residual=(low-high-d)/SCALE,
         budget_margin=(high+d-low)/SCALE)


def raw_feasible(graph,s,q,released,tau):
    lo=np.maximum(0,s-tau)
    up=np.minimum(SCALE,s+tau)
    edits=set(released)
    fixed=sorted(set(q)-edits)
    lo[fixed]=up[fixed]=s[fixed]
    lo[list(edits)],up[list(edits)]=0,SCALE
    a=lo.copy()
    for p in reversed(graph.reference.order):
        for c,tol in graph.reference.outgoing[p]:
            a[p]=max(a[p],a[c]-int(tol*SCALE))
    if np.any(a>up):
        residual=lo[graph.c]-up[graph.p]-graph.d
        i=int(np.argmax(residual))
        if residual[i]<=0:
            raise ArithmeticError("independent reverse infeasibility lost its path")
        return False,pair_evidence(graph,s,graph.p[i],graph.c[i],tau,set(q),edits),None
    if not graph.verify(a,lo,up):
        raise ArithmeticError("independent witness violated an original edge")
    return True,None,[int(a[v])/SCALE for v in q]


def trace(state,q,tau):
    g=state.g
    forced,pairs=state.rules(set(q),tau)
    if forced is None:
        raise ValueError("counterexample background should be feasible")
    half,_=state.by_budget[tau]
    forced_pair={}
    for v in forced:
        candidates=[(a,b) for a,b in half if v in (a,b) and (a not in q or b not in q)]
        forced_pair[v]=min(candidates,key=lambda p:(-state.conflicts[p],tuple(g.mids[x] for x in p)))
    fixed={v:state.conflicts[p]-tau for v,p in forced_pair.items()}
    edits=set()
    result=[]
    while True:
        remaining={pair:value for pair,value in pairs.items() if not edits.intersection(pair)}
        remaining.update({(v,):gap for v,gap in fixed.items() if v not in edits})
        if not remaining:
            return result,edits
        conflict=min(remaining,key=lambda e:(-remaining[e],tuple(g.mids[v] for v in e)))
        counts={v:sum(v in a for a in remaining) for v in conflict}
        choice=min(conflict,key=lambda v:(-counts[v],int(state.s[v]),g.mids[v]))
        p,c=conflict if len(conflict)==2 else forced_pair[conflict[0]]
        result.append(dict(step=len(result)+1,remaining=len(remaining),effective_gap=remaining[conflict]/SCALE,
                           forced=len(conflict)==1, conflict=[g.mids[v] for v in conflict],chosen=g.mids[choice],
                           endpoint_degrees={g.mids[v]:d for v,d in counts.items()},
                           path=pair_evidence(g,state.s,p,c,tau,set(q),edits)))
        edits.add(choice)


def replay(graph,ids,scores,n4,out):
    archive=P4/"evidence/boundary-full-greedy-counterexamples.jsonl.gz"
    checked(archive,"previous_counterexample")
    target=LOCK["replay"]["id"]
    candidates=[r for r in read_rows(archive) if r["id"]==target]
    keys={(r["id"],r["model"],r["t"],tuple(r["q_mid"])) for r in candidates}
    if len(keys)!=1 or len(candidates)!=2:
        raise ArithmeticError("expected two source records describing one genuine bundle")
    r=candidates[0];q=r["q"];tau=TAUS[r["t"]]
    assert ids[r["i"]]==target and r["q_mid"]==[graph.mids[v] for v in q] and r["model"]=="vit"
    s=scores["vit"][r["i"]]
    state=Scores(graph,s)
    records=[]
    feasible=[]
    hist={}
    for n in range(9):
        yes=0
        for e in itertools.combinations(q,n):
            ok,blocker,z=raw_feasible(graph,s,q,e,tau)
            mids=[graph.mids[v] for v in e]
            if ok:
                yes+=1
                feasible.append(mids)
            records.append(dict(released=mids,feasible=ok,blocking_path=blocker,query_solution=z))
        hist[n]=dict(total=len(list(itertools.combinations(q,n))),feasible=yes)
    steps,released=trace(state,q,tau)
    result=greedy(state,q,tau)
    optimum,edit=state.l0(q,tau)
    assert len(records)==256 and hist[0]["feasible"]==hist[1]["feasible"]==hist[2]["feasible"]==0
    assert hist[3]["feasible"]>0 and optimum==3 and len(released)==4 and released==set(result["released"])
    assert sorted(graph.mids[v] for v in released)==sorted(r["greedy_edit_mid"])
    assert sorted(graph.mids[v] for v in edit)==sorted(r["exact_edit_mid"])
    ceiling=json.loads((P4/"evidence/boundary-full-summary.json").read_bytes())["top4_ceiling"]
    response=dict(image=target,model="vit",tau=".15",q_mid=r["q_mid"],score_by_mid={graph.mids[v]:int(s[v])/SCALE for v in q},
                  source_families=sorted(x["family"] for x in candidates),unique_bundles=1,check_count=len(records),
                  subset_histogram=hist,minimum_valid_sets=[x for x in feasible if len(x)==3],
                  greedy_trace=steps,greedy_released=sorted(graph.mids[v] for v in released),
                  historical_top4=ceiling)
    save_rows(out/"replay-subsets.jsonl.gz",records)
    dump(out/"replay.json",response)
    print(f"counterexample independently replayed: 256 subsets, {hist[3]['feasible']} optima of size 3, greedy {len(released)}",flush=True)


def d_and_k(r):
    d=all(x is not None and x<=1 for x in r["single"])
    return d,d and (r["l0"] is None or r["l0"]>1)


def diagnostic(graph,s,row):
    tau=row["tau_grid"] if "tau_grid" in row else TAUS[row["t"]]
    q=set(row["q"])
    gaps=s[graph.c]-s[graph.p]-graph.d
    required=(gaps>0)&np.isin(graph.p,row["q"])&np.isin(graph.c,row["q"])
    endpoint=lambda p,c: int(p in q)+int(c in q)
    best=None
    for action in [(),*((v,) for v in sorted(q))]:
        lower=np.maximum(0,s-tau);upper=np.minimum(SCALE,s+tau)
        fixed=list(q-set(action));lower[fixed]=upper[fixed]=s[fixed]
        lower[list(action)],upper[list(action)]=0,SCALE
        values=lower[graph.c]-upper[graph.p]-graph.d
        j=int(np.argmax(values))
        record=(int(values[j]),len(action),action,j)
        if best is None or record<best:
            best=record
    val,_,edit,j=best
    p,c=int(graph.p[j]),int(graph.c[j])
    rhs=dict(best_0_or_1_release=[graph.mids[v] for v in edit],tightest_pair=pair_evidence(graph,s,p,c,tau,q,set(edit)),
             feasible_with_budget=val<=0,query_structure="antichain" if row["antichain"] else "comparable",
             query_scores={graph.mids[v]:int(s[v])/SCALE for v in row["q"]},tau=tau/SCALE,
             query_components=sorted({int(graph.components[v]) for v in row["q"]}),
             positive_raw_paths=int(np.count_nonzero(gaps>0)),anchor_conflicts=int(np.count_nonzero(required)),
             anchor_background_conflicts=int(sum(g>tau and endpoint(int(a),int(b))==1 for a,b,g in zip(graph.p,graph.c,gaps))),l0=row["l0"])
    return rhs


def nonlinear(g,ids,n4,out):
    draws=paired_draws(range(len(ids)))
    map_values={}
    for name in ("crossfit","platt","affine","native"):
        path=n4/"calibration-full"/f"vit-{name}-mapping.npz"
        if digest(path)!=LOCK["prior_mapping_hashes"][path.name]["sha256"]:
            raise ValueError("nonlinear comparison input hash mismatch")
        with np.load(path,allow_pickle=False) as f:
            if f["ids"].tolist()!=list(ids) or f["mids"].tolist()!=list(g.mids):
                raise ValueError("nonlinear comparison score axes differ")
            map_values[name]=f["grid"]
    base=prior_rows(n4,"crossfit","vit",1)
    plt=prior_rows(n4,"platt","vit",1)
    plteq=prior_rows(n4,"platt","vit",3)
    for a,b,c in zip(base,plt,plteq):
        if not a["id"]==b["id"]==c["id"] or not a["q"]==b["q"]==c["q"]:
            raise ValueError("paired comparison ImageID/MID keys differ")
    verified={}
    from shared import marginal
    for name,expected in (("crossfit",(134,2791)),("native",(0,3000)),("affine",(0,3000)),("platt",(3,3000)),("platt_eq",(107,2791))):
        rows=plteq if name=="platt_eq" else prior_rows(n4,name,"vit",1)
        result=marginal(rows)
        if (result["K"],result["D"])!=expected:
            raise ValueError(f"expected NEXT-004 anchor cell does not match: {name}")
        verified[name]=result
    comparisons={}
    for label,alt in (("same_absolute_tau",plt),("equal_count_tau",plteq)):
        counter=Counter()
        examples={"resolved":[],"persistent":[],"emergent":[]}
        rows=[]
        for a,b in zip(base,alt):
            old_d,old_k=d_and_k(a);new_d,new_k=d_and_k(b)
            tags=dict(prior_D=old_d,prior_K=old_k,new_D=new_d,new_K=new_k)
            rows.append(dict(id=a["id"],q=a["q"],**tags))
            if old_d and new_d:
                key="persistent" if old_k and new_k else "resolved" if old_k else "emergent" if new_k else "non_event"
                counter[key]+=1
                if key in examples:
                    examples[key].append((a,b))
            elif new_d:
                counter["D_enter"]+=1
                counter["K_enter_with_D"]+=new_k
            elif old_d:
                counter["D_exit"]+=1
                counter["K_exit_with_D"]+=old_k
        select={}
        for key,items in examples.items():
            cohort=sorted(items,key=lambda ab:seed_for(20261227,label,key,ab[0]["id"]))[:2]
            select[key]=[dict(id=a["id"],q=[g.mids[v] for v in a["q"]],
               original=diagnostic(g,map_values["crossfit"][a["i"]],a),platt=diagnostic(g,map_values["platt"][b["i"]],b)) for a,b in cohort]
        path=out/f"{label}-rows.jsonl.gz"
        save_rows(path,rows)
        comparisons[label]=dict(counts=counter,paired=paired(alt,draws,base),examples=select,rows_sha256=digest(path),
                                alternate_tau=alt[0]["tau_grid"]/SCALE if "tau_grid" in alt[0] else .20)
    dump(out/"nonlinear.json",dict(verified_cells=verified,comparisons=comparisons))
    print("Verified all five fixed-query reference cells and emitted event transition path evidence",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for key in ("data","n3","n4","out"):
        p.add_argument(f"--{key}",type=Path,required=True)
    p.add_argument("--nonlinear-only",action="store_true")
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=a.nonlinear_only)
    graph,ids,scores,*_=inputs(a.data,a.n3)
    if not a.nonlinear_only:
        replay(graph,ids,scores,a.n4,a.out)
    nonlinear(graph,ids,a.n4,a.out)
