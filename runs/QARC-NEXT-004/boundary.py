"""Evaluate repair heuristics on previously untested real query families."""
import argparse
from collections import Counter,defaultdict
from fractions import Fraction
import json
from pathlib import Path
import time

import numpy as np

from common import LOCK,P3,SCALE,TAUS,Scores,audit_pick,digest,dump,inputs,rate,read_rows,reference,save_rows,seed_for
from repair import greedy,project
from qarc_v2.optimization import solve_l1
from qarc_v2.certificates import verify_l1
from verify_saved import certified_projection,verified_witness


def check_lp(state,row,problem):
    proj=project(state,row["q"],TAUS[row["t"]])
    certified_projection(state,row["q"],TAUS[row["t"]],proj)
    baseline=solve_l1(problem,time_limit=2)
    if (proj["status"]=="infeasible")!=(baseline.status=="infeasible") and baseline.status not in {"uncertain","timeout","limit"}:
        raise ArithmeticError("full LP status disagrees with projection")
    cert={}
    if baseline.scores is not None:
        verdict=verify_l1(problem,baseline.dual,scores=baseline.scores)
        if verdict.status=="invalid" or ("upper" in proj and (Fraction(proj["upper"],SCALE)<verdict.lower or
                                             Fraction(proj["lower"],SCALE)>verdict.upper)):
            raise ArithmeticError("nonoverlapping projected/full L1 intervals")
        cert=dict(lower=str(verdict.lower),upper=str(verdict.upper))
    return dict(full_status=baseline.status,full_certificate=cert,projection=proj)


def run(data,prev,out,smoke):
    t0=time.perf_counter()
    out.mkdir(parents=True,exist_ok=False)
    graph,ids,scores,_,_,receipt=inputs(data,prev)
    ceiling=json.loads((P3/"evidence/baselines-m5.json").read_bytes())
    cap=sum(r["baseline"]["greedy"]["verified_feasible"] for r in ceiling)
    hits=sum(r["baseline"]["greedy"]["equal_L0"] for r in ceiling)
    if cap!=15816 or hits!=cap:
        raise ValueError("NEXT-003 top4 ceiling evidence changed")
    dump(out/"inputs.json",dict(receipt,ceiling_no_rerun=dict(feasible=cap,equal_L0=hits)))
    hashes={}
    groups=defaultdict(list)
    failures=[]
    examples=[]
    counts=Counter()
    stop=LOCK["stop"]["cpu_seconds_per_stage"]
    parent_manifest=json.loads((P3/"evidence/full-runtime.json").read_bytes())["batches"]
    for item in parent_manifest:
        if time.perf_counter()-t0>stop:
            raise TimeoutError("baseline wall limit; completed batches retained")
        file=prev/"full"/item["file"]
        if digest(file)!=item["sha256"]:
            raise ValueError("original comparison checksum mismatch")
        states={}
        output=[]
        for r in read_rows(file):
            if (r["family"]=="top" and r["k"]!=8) or (smoke and r["i"]>=16):
                continue
            if r["status"]!="evaluated":
                counts[r["model"],r["family"],r["status"]]+=1
                output.append(r)
                continue
            model,i=r["model"],r["i"]
            if ids[i]!=r["id"]:
                raise ValueError("image ID row mismatch while applying boundary baselines")
            if i not in states:
                states[i]=Scores(graph,scores[model][i])
            state=states[i]
            tau=TAUS[r["t"]]
            q=r["q"]
            try:
                a,b=greedy(state,q,tau),greedy(state,q,tau,confidence=True)
                forced,conflicts=state.rules(set(q),tau)
                initial_cases=dict(conflict_pairs=len(conflicts) if conflicts is not None else 0,
                                   forced_edits=len(forced) if forced is not None else 0,
                                   score_ties=len(q)-len({int(state.s[v]) for v in q}),
                                   max_pair_gap_ties=sum(x==max(conflicts.values()) for x in conflicts.values()) if conflicts else 0)
                for result in (a,b):
                    if (result["status"]=="infeasible")!=(r["l0"] is None):
                        raise ArithmeticError("heuristic feasibility differs from certified matching")
                    if result["status"]=="feasible":
                        verified_witness(state,q,tau,result)
                        if len(result["edits"])<r["l0"]:
                            raise ArithmeticError("heuristic edited fewer nodes than L0 exact")
                resolved=dict(r,greedy=a,confidence=b,structure=initial_cases)
                if a["status"]=="feasible" and len(a["edits"])>r["l0"]:
                    reference(graph,r,scores[model][i])
                    examples.append(dict(resolved,q_mid=[graph.mids[v] for v in q],
                        exact_edit_mid=[graph.mids[v] for v in r["edits"]],
                        greedy_edit_mid=[graph.mids[v] for v in a["edits"]],
                        conflicts=[[graph.mids[x],graph.mids[y],int(gap)] for (x,y),gap in conflicts.items()]))
                output.append(resolved)
                groups[model,r["family"],r["t"]].append(resolved)
            except (ArithmeticError,ValueError) as exc:
                failures.append(dict(r,error=str(exc)))
        if output:
            save_rows(out/file.name,output)
            hashes[file.name]=digest(out/file.name)
    audit=[]
    summary=[]
    for (model,family,t),rows in sorted(groups.items()):
        feasible=[r for r in rows if r["l0"] is not None]
        infeasible=[r for r in rows if r["l0"] is None]
        order=lambda r:seed_for(20261227,"boundary",model,family,t,r["id"])
        for r in sorted(feasible,key=order)[:3]+sorted(infeasible,key=order)[:1]:
            try:
                problem=reference(graph,r,scores[model][r["i"]])
                lp=check_lp(Scores(graph,scores[model][r["i"]]),r,problem)
                audit.append(dict(id=r["id"],model=model,family=family,t=t,q=r["q"],l0=r["l0"],**lp))
            except (ArithmeticError,ValueError) as exc:
                failures.append(dict(r,error=str(exc)))
        methods={}
        for name in ("greedy","confidence"):
            excess=[len(r[name]["edits"])-r["l0"] for r in feasible]
            methods[name]=dict(exact_edit_match=rate(sum(v==0 for v in excess),len(excess)),
                               excess=Counter(excess),mean_extra=float(np.mean(excess)) if excess else None,
                               status=Counter(r[name]["status"] for r in rows),
                               median_us=float(np.median([r[name]["us"] for r in rows])))
        summary.append(dict(model=model,family=family,t=t,tau=LOCK["tau"][t],N=len(rows),feasible=len(feasible),
                            infeasible=len(infeasible),ties=Counter(str(r["structure"]["score_ties"]) for r in rows),
                            initial_max_pair_ties=sum(r["structure"]["max_pair_gap_ties"]>1 for r in rows),methods=methods))
        print(f"boundary {model}/{family}/{LOCK['tau'][t]}: feasible={len(feasible)}; greedy excess={len(feasible)-methods['greedy']['exact_edit_match']['num']}",flush=True)
    save_rows(out/"greedy-counterexamples.jsonl.gz",examples)
    dump(out/"audit.json",dict(audits=audit,failures=failures))
    dump(out/"summary.json",dict(cells=summary,top4_ceiling=dict(feasible=cap,equal_L0=hits,rerun=False),
                                  exact_verified_greedy_counterexamples=len(examples),errors=failures,
                                  non_evaluated=[dict(model=k[0],family=k[1],status=k[2],n=v) for k,v in counts.items()],
                                  hashes=hashes,preflight_graph_seconds=receipt["preflight_and_graph_seconds"],
                                  wall_seconds=time.perf_counter()-t0,reference_audits=len(audit)))
    if failures:
        raise ArithmeticError("baseline discrepancies retained")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for flag in ("data","prev","out"):
        p.add_argument(f"--{flag}",required=True,type=Path)
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    run(args.data,args.prev,args.out,args.smoke)
