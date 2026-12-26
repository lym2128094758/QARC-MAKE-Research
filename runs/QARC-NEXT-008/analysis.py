"""Frozen M5 and COCO JPEG statistics, with real-data independent verification."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.special import expit

from protocol import (P2,P3,P4,P6,P7,P7B,RUN,OLD_KEY,check,coco_manifest,digest,dump,gate,
                      identity,read,rows,save_rows)
from withdrawal import STRATEGIES, evaluate_case, metrics

sys.path.insert(0,str(P7B))
from solve import DirectOracle, ExternalGraph
from diagnose import EPS,SCALE,TAUS,Graph,Scores,hierarchy
from repair import greedy
from reference006 import contingency,reconstruct
from statistics006 import bootstrap,ci,counts,draw_totals,paired

TAU=TAUS[1]
M5_EXPECTED={"old":134,"coco":91}


def official_handoff(out):
    """Read the two published records only, for the task's static cross-check."""
    evidence=P7/"evidence"
    primary=read(evidence/"prevalence.json")
    independent=read(evidence/"independent-audit.json")
    a=rows(check(evidence/"per-image.jsonl.gz",primary["per_image_sha256"]))
    b=rows(check(evidence/"per-image-audit.jsonl.gz",independent["per_image_audit_sha256"]))
    histogram=Counter()
    outside=Counter()
    shared=set()
    for output,audit in zip(a,b,strict=True):
        iid=output["id"]
        if iid!=audit["id"] or iid in shared:
            raise ValueError("Frozen public handoff row IDs differ")
        shared.add(iid)
        masks=[m for m in range(16) if audit["feasible_subset_bitmask"]&(1<<m)]
        answer=min((m.bit_count() for m in masks),default=None)
        if output["l0"]!=answer or output["single"]!=audit["singletons"]:
            raise ArithmeticError(f"Published static handoff mismatch: {iid}")
        if all(v in (0,1) for v in output["single"]):
            histogram[answer]+=1
        else:
            outside["total"]+=1
            outside["joint_infeasible"]+=answer is None
    if len(shared)!=3000 or dict(histogram)!={0:2218,1:415,2:98,3:19,4:1} or dict(outside)!={
            "total":249,"joint_infeasible":190}:
        raise ArithmeticError("Published handoff distributions differ")
    dump(out/"formal-handoff.json",dict(records=3000,inside_D=dict(sorted(histogram.items())),outside_D=outside,
         source_sha256=[primary["per_image_sha256"],independent["per_image_audit_sha256"]],
         purpose="static audit of published results at the frozen formal commit, no image, label, score or solver access"))


def compare_archives(path,mode):
    if mode=="old":
        return [r for r in rows(path) if r["cell"]==OLD_KEY]
    return [r for r in rows(path) if (r["mapping"],r["k"],r["t"])==("standardized",4,1)]


def inputs(paths,kind):
    source_path=paths[f"{kind}_raw"]
    with np.load(source_path,allow_pickle=False) as file:
        ids=file["ids"].tolist()
        mids=file["mids"].tolist()
        cos=file["cos"]
    if cos.shape!=(len(ids),len(mids)) or cos.dtype!=np.float32 or not np.isfinite(cos).all():
        raise ValueError(f"Invalid cached {kind} raw scores")
    if kind=="coco":
        graph=ExternalGraph(read(paths["coco_graph"]))
        if ids!=[r["id"] for r in coco_manifest(paths)] or mids!=list(graph.mids):
            raise ValueError("COCO row identity or MID axis drift")
        params=read(paths["coco_params"])
    else:
        with paths["old_manifest"].open(encoding="utf8",newline="") as f:
            if ids!=sorted(r["ImageID"] for r in csv.DictReader(f)):
                raise ValueError("Old Open Images row axis drift")
        if mids!=paths["old_mid"].read_text(encoding="utf8").splitlines():
            raise ValueError("Old Open Images MID axis drift")
        links,_=hierarchy(paths["old_hierarchy"],set(mids))
        graph=Graph(mids,links)
        params=read(paths["old_params"])["parameters"]["standardized"]
    probability=expit((cos.astype(float)-params["center"])/params["scale"])
    grid=np.rint(np.ldexp(probability,40)).astype(np.int64)*25
    ranked=np.lexsort((np.broadcast_to(graph.lex,cos.shape),-probability),axis=1)[:,:4]
    archived=compare_archives(paths[f"{kind}_events_base"],kind)
    if ids!=[r["id"] for r in archived] or any(r["q"]!=q.tolist() for r,q in zip(archived,ranked,strict=True)):
        raise ValueError("Cached exact outcomes or query ranks differ from replayed frozen map")
    if any(r["status"]!="evaluated" for r in archived):
        raise ValueError("Prior main cell contains unresolved results")
    return graph,ids,mids,cos,params,grid,ranked,archived


def is_event(r):
    return (r["status"]=="evaluated" and all(x in (0,1) for x in r["single"]) and
            (r["l0"] is None or r["l0"]>1))


def labels(paths,kind,ids,mids):
    if kind=="old":
        with np.load(paths["old_labels"],allow_pickle=False) as f:
            a={x:i for i,x in enumerate(f["ids"])}
            b={x:i for i,x in enumerate(f["mids"])}
            y=f["labels"][np.ix_([a[i] for i in ids],[b[m] for m in mids])]
        if set(np.unique(y))!={-1,0,1}:
            raise ValueError("Unexpected known/unknown label semantics")

        def get(iids,i,v):
            return {1:"direct_positive",0:"explicit_negative",-1:"unknown"}[int(y[i,v])]

        return get
    data={r["id"]:r for r in rows(paths["coco_annotation"]) if r["role"]=="analysis"}
    if set(data)!=set(ids):
        raise ValueError("Coco annotation provenance incomplete for analysis")
    meta=read(paths["coco_graph"])["nodes"]

    def get(iids,i,v):
        row=data[iids[i]]
        item=meta[v]
        if item["label_id"] is not None and str(item["label_id"]) in row["direct_present_area"]:
            return "direct_positive"
        return "ancestor_implied" if item["id"] in row["ancestor_implied_present"] else "unannotated"

    return get


def metric_diff(a,b,draws):
    shared=np.isfinite(a)&np.isfinite(b)
    x=np.where(shared,a-b,0.)
    weights,ix=draws
    num=np.zeros(weights.shape[1],dtype=np.float64)
    den=np.zeros_like(num)
    np.add.at(num,ix,x)
    np.add.at(den,ix,shared)
    num,den=weights@num,weights@den
    valid=np.divide(num,den,out=np.full(len(den),np.nan),where=den!=0)
    return dict(paired_images=int(shared.sum()),mean_delta=float(x[shared].mean()) if shared.any() else None,**ci(valid))


def query_coverage(records):
    result={}
    for method in STRATEGIES:
        total=Counter()
        for row in records:
            runs=row["policies"][method] if method=="random" else [row["policies"][method]]
            for z in runs:
                if z is None:
                    continue
                removed={str(v) for v in z["removed"]}
                for v,name in row["labels"].items():
                    total["removed_"+name if v in removed else "retained_"+name]+=1
        result[method]=dict(total)
    return result


def repair_metrics(repairs,ids):
    finite=[r for r in repairs if r["l0"] is not None]
    clean=[r["id"] for r in finite]
    draws=bootstrap(clean)
    outcomes={}
    vectors={}
    for method in ("greedy","confidence_order"):
        x=np.array([len(r[method]["edits"])-r["l0"] for r in finite])
        vectors[method]=x
        outcomes[method]=dict(finite=len(x),infeasible=len(ids)-len(x),suboptimal=int((x>0).sum()),
                              mean_gap=float(x.mean()),max_gap=int(x.max()),histogram=dict(Counter(map(int,x))),
                              paired_gap=metric_diff(x,np.zeros(len(x)),draws),
                              mean_runtime_us=float(np.mean([r[method]["us"] for r in repairs])),
                              reused=bool(repairs[0]["reused"]))
    outcomes["confidence_minus_greedy"]=metric_diff(vectors["confidence_order"],vectors["greedy"],draws)
    return outcomes


def m5(assets,out,kind):
    start=time.perf_counter()
    lock,p=gate(assets)
    graph,ids,mids,_,_,grid,_,archive=inputs(p,kind)
    selected=[i for i,r in enumerate(archive) if is_event(r)]
    if len(selected)!=M5_EXPECTED[kind]:
        raise ArithmeticError(f"Mismatch in frozen K count for {kind}: {len(selected)}")
    known=labels(p,kind,ids,mids)
    result={}
    repairs=[]
    cases=[]
    for i,(iid,r) in enumerate(zip(ids,archive,strict=True)):
        if kind=="old":
            sample=Scores(graph,grid[i])
            if sample.l0(r["q"],TAU)[0]!=r["l0"] or sample.singletons(r["q"],TAU,False)!=r["single"]:
                raise ArithmeticError(f"Prior old clean outcome differs on {iid}")
            methods={name:greedy(sample,r["q"],TAU,confidence=(name=="confidence_order"))
                     for name in ("greedy","confidence_order")}
        else:
            methods=r["baselines"]
        for key,v in methods.items():
            if (r["l0"] is None)!=(v["status"]=="infeasible") or (
                    r["l0"] is not None and len(v["edits"])<r["l0"]):
                raise ArithmeticError(f"Invalid baseline value for {kind}/{iid}/{key}")
        repairs.append(dict(id=iid,l0=r["l0"],q=r["q"],reused=kind=="coco",**methods))
    for budget in lock["m5"]["budgets"]:
        results=[]
        for i in selected:
            iid=ids[i]
            r=archive[i]
            q=r["q"]
            state=Scores(graph,grid[i])
            try:
                if state.l0(q,TAU)[0]!=r["l0"] or state.singletons(q,TAU,False)!=r["single"]:
                    raise ArithmeticError("Archived event is not reproducible")
                packet=evaluate_case(graph,state,q,iid,kind,budget)
            except (ValueError,ArithmeticError) as exc:
                dump(out/f"{kind}-m5-failure.json",dict(id=iid,budget=budget,error=str(exc),prior=r))
                raise
            lower=max(0,r["l0"]-budget) if r["l0"] is not None else None
            exact=packet["policies"]["exact"]
            if exact is not None and (lower is None or len(exact["removed"])<lower):
                raise ArithmeticError("M5 optimum violated lower bound")
            row=dict(id=iid,budget=budget,q=q,l0=r["l0"],lower_bound=lower,
                     labels={str(v):known(ids,i,v) for v in q},**packet)
            if exact is None or len(exact["removed"])>lower:
                cases.append(dict(id=iid,budget=budget,q=[mids[j] for j in q],l0=r["l0"],lower_bound=lower,
                                  exact_removed=None if exact is None else [mids[v] for v in exact["removed"]]))
            results.append(row)
        ordered=[r["id"] for r in results]
        draws=bootstrap(ordered)
        outcome=metrics(results)
        exact=outcome["exact"][1]
        result[str(budget)]=dict(
            policy={k:v[0] for k,v in outcome.items()},
            difference_vs_exact={k:metric_diff(x,exact,draws) for k,(_,x) in outcome.items() if k!="exact"},
            coverage=query_coverage(results),
            verified={k:sum(r["independent"][k] for r in results) for k in results[0]["independent"]})
        save_rows(out/f"{kind}-m5-delta{budget}.jsonl.gz",results)
        print(kind,"M5 budget",budget,"events",len(results),"exact feasible",outcome["exact"][0]["feasible"],flush=True)
    a=np.array([r["policies"]["exact"] is not None for r in rows(out/f"{kind}-m5-delta0.jsonl.gz")])
    b=np.array([r["policies"]["exact"] is not None for r in rows(out/f"{kind}-m5-delta1.jsonl.gz")])
    if np.any(a&~b):
        raise ArithmeticError("Budget relaxation did not preserve feasibility")
    vectors=[]
    for budget in (0,1):
        vectors.append(np.array([len(z["removed"]) if (z:=r["policies"]["exact"]) is not None else np.nan
                                  for r in rows(out/f"{kind}-m5-delta{budget}.jsonl.gz")]))
    primary_ids=[ids[i] for i in selected]
    save_rows(out/f"{kind}-repair-baselines.jsonl.gz",repairs)
    dump(out/f"{kind}-m5-summary.json",dict(
        dataset=kind,source_sha256=digest(p[f"{kind}_events_base"]),cohort_sha256=identity(ids),
        event_ids=primary_ids,event_ids_sha256=identity(primary_ids),n=len(selected),budget=result,
        exact_strict_minus_budget=metric_diff(vectors[0],vectors[1],bootstrap(primary_ids)),
        joint_repair=repair_metrics(repairs,ids),lower_bound_cases=cases,
        known_semantics="Explicit old known labels; COCO recorded positives and separate implied ancestors; unknown is not negative.",
        runtime_seconds=time.perf_counter()-start))


def audit_jpeg(graph,grid,row):
    oracle=DirectOracle(graph,grid)
    q=row["q"]
    optimum,feasible=oracle.enumerate(q,TAU,False)
    singles=[oracle.enumerate([v],TAU,False)[0] for v in q]
    if (optimum,singles)!=(row["l0"],row["single"]):
        raise ArithmeticError("JPEG independent optimum/singleton mismatch")
    state=Scores(graph,grid)
    witness=None if optimum is None else graph.witness(*state.bounds(q,row["edits"],TAU))
    oracle.check_witness((optimum,row["edits"],witness),q,TAU,False,feasible)
    return dict(id=row["id"],k=len(q),min_l0=optimum,single=singles,
                feasible_subset_mask=sum(1<<i for i,v in enumerate(feasible) if v))


def m6(assets,out):
    sys.path.insert(0,str(P4))
    from common import trial
    start=time.perf_counter()
    lock,p=gate(assets)
    graph,ids,mids,clean_cos,params,clean_grid,clean_rank,clean=inputs(p,"coco")
    source=out/"m6-score"
    claim=read(source/"summary.json")
    if claim["protocol_sha256"]!=digest(RUN/"protocol.json"):
        raise ValueError("Wrong JPEG score protocol")
    draws=bootstrap(ids)
    destination=out/"m6"
    destination.mkdir(exist_ok=True)
    cells=[]
    audits,anomalies,discrepancies=[],[],[]
    hashes={}
    for quality in [0,*lock["m6"]["qualities"]]:
        if quality:
            r=claim["conditions"][str(quality)]
            q=source/f"q{quality}"
            with np.load(check(q/"scores.npz",r["scores_sha256"]),allow_pickle=False) as f:
                if f["ids"].tolist()!=ids or f["mids"].tolist()!=mids:
                    raise ValueError("Stale JPEG score axes")
                cos=f["cos"]
            available=np.isfinite(cos).all(axis=1)
            rec=list(rows(check(q/"media.jsonl.gz",r["media_sha256"])))
            if ([v["id"] for v in rec]!=ids or len(rec)!=len(ids) or
                    any(bool(is_valid)!=(v["status"]=="encoded") for is_valid,v in zip(available,rec,strict=True))):
                raise ValueError("Media receipts and score rows diverge")
            vals=expit((np.where(available[:,None],cos,0.).astype(float)-params["center"])/params["scale"])
            grid=np.rint(np.ldexp(vals,40)).astype(np.int64)*25
            rank=np.lexsort((np.broadcast_to(graph.lex,vals.shape),-vals),axis=1)[:,:4]
        else:
            cos,grid,rank=clean_cos,clean_grid,clean_rank
            available=np.ones(len(ids),dtype=bool)
        bundles={"fixed_clean":[],"own":[]}
        for i,iid in enumerate(ids):
            overlap=len(set(rank[i])&set(clean_rank[i])) if available[i] else None
            state=Scores(graph,grid[i]) if available[i] and quality else None
            cached={}
            for track,query in (("fixed_clean",clean_rank[i]),("own",rank[i])):
                key=tuple(map(int,query))
                if not available[i]:
                    row=dict(id=iid,k=4,q=list(key) if track=="fixed_clean" else [],status="missing_media",
                             single=[],edits=[],l0=None,a2=None)
                elif not quality:
                    row={name:clean[i][name] for name in ("id","k","q","status","single","edits","l0")}
                else:
                    if key not in cached:
                        candidate=trial(state,iid,i,query,1,TAU)
                        gap=grid[i,graph.c]-grid[i,graph.p]-graph.d
                        boundary=bool(any(np.any(np.abs(gap-v)<=25) for v in (0,TAU,2*TAU)))
                        if boundary:
                            candidate.update(status="numerical_unresolved",boundary=True)
                        cached[key]=candidate
                    row=cached[key].copy()
                row.update(quality=quality,track=track,query_overlap=overlap,cosine_mae=
                           float(np.abs(cos[i]-clean_cos[i]).mean()) if available[i] else None)
                bundles[track].append(row)
        for track,records in bundles.items():
            name=f"q{quality}-{track}"
            status=counts(records)
            cmp=paired(records,clean,draws)
            scalar=contingency(records,clean)
            if (any(status[k]!=v for k,v in reconstruct(records).items()) or
                    any(cmp[k]!=v for k,v in scalar.items())):
                raise ArithmeticError(f"Independent quantity recomputation differs: {name}")
            record_audit=[]
            sampled=sorted(range(len(ids)),key=lambda j:sha256(f"{lock['intervals']['bootstrap_seed']}:{name}:{ids[j]}".encode()).hexdigest())[:30]
            inspect=set(sampled) if quality else set()
            if quality:
                inspect.update(i for i,r in enumerate(records) if r["status"]!="evaluated" or
                               (r["l0"] is None)!=(clean[i]["l0"] is None) or
                               is_event(r)!=is_event(clean[i]))
            for i in sorted(inspect):
                r=records[i]
                if r["status"]!="evaluated":
                    anomalies.append(dict(id=ids[i],quality=quality,track=track,status=r["status"]))
                if available[i]:
                    try:
                        verified=audit_jpeg(graph,grid[i],r)
                        record_audit.append(dict(verified,quality=quality,track=track,sha_sample=i in sampled,
                                                 audited_status=r["status"]))
                    except (ArithmeticError,ValueError) as fault:
                        discrepancies.append(dict(id=ids[i],quality=quality,track=track,error=str(fault),row=r))
            audits.extend(record_audit)
            valid=[r for r in records if r["query_overlap"] is not None]
            path=destination/(name+".jsonl.gz")
            save_rows(path,records)
            hashes[path.name]=digest(path)
            cells.append(dict(quality=quality,track=track,allocated=len(ids),**status,paired_vs_clean=cmp,
                              mean_overlap=float(np.mean([r["query_overlap"] for r in valid])) if valid else None,
                              exact_query_set_matches=sum(r["query_overlap"]==4 for r in valid),
                              all_joint_infeasible_changed=int(status["joint_infeasible"]-sum(r["l0"] is None for r in clean)),
                              independent_count=len(record_audit)))
        print("M6 computed and audited",quality,flush=True)
    dump(destination/"audits.json",dict(verified=audits,anomalies=anomalies,discrepancies=discrepancies))
    if discrepancies:
        raise ArithmeticError(f"{len(discrepancies)} independent discrepancies")
    dump(destination/"summary.json",dict(cells=cells,row_hashes=hashes,seconds=time.perf_counter()-start,
        contrasts="predeclared fixed-clean Q20 focus, the remainder exploratory sensitivity",
        cohort_identity_sha256=identity(ids),unique_images=len(ids),configured_evaluations=sum(c["allocated"] for c in cells),
        jpeg_conditional_cells=6,independent_audits=len(audits),anomalies=len(anomalies)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--stage",choices=("old","coco","m6","formal-handoff"),required=True)
    a=p.parse_args()
    if a.stage=="formal-handoff":
        official_handoff(a.out)
    elif a.stage=="m6":
        m6(a.assets,a.out)
    else:
        m5(a.assets,a.out,a.stage)
