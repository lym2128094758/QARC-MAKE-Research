"""Calibration sensitivity on identical verified scores, queries, and image pairs."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from common import (LOCK, P3, RUN, SCALE, TAUS, Scores, audit_pick, digest, dump, inputs,
                    lattice, marginal, paired, paired_draws, read_rows, reference, save_rows, top4, trial)


def brier_ece(prob, labels):
    mask=labels>=0
    p,y=prob[mask],labels[mask]
    if not len(y):
        return dict(known=0,brier=None,ece=None,bins=[])
    bins=np.minimum(9,np.floor(p*10)).astype(int)
    groups=[]
    for k in range(10):
        select=bins==k
        groups.append(dict(n=int(select.sum()),mean_score=float(p[select].mean()) if select.any() else None,
                           fraction_positive=float(y[select].mean()) if select.any() else None))
    return dict(known=len(y),positive=int(y.sum()),negative=int(len(y)-y.sum()),
                label_cell_coverage=len(y)/labels.size, brier=float(np.mean((p-y)**2)),
                ece=sum(g["n"]*abs(g["mean_score"]-g["fraction_positive"]) for g in groups if g["n"])/len(y),bins=groups)


def platt(raw, labels, folds):
    probs=np.empty(raw.shape,dtype=float)
    receipt=[]
    for k in range(5):
        test=folds==k
        train=(~test)[:,None]&(labels>=0)
        x,y=raw[train].astype(float),labels[train].astype(float)
        pos,neg=int(y.sum()),int(len(y)-y.sum())
        if min(pos,neg)<30 or np.std(x)==0:
            raise ValueError(f"fold {k} lacks both signs or nonconstant logits: {pos}/{neg}")
        mu,sigma=float(x.mean()),float(x.std())
        x=(x-mu)/sigma

        def objective(theta):
            a,b=theta
            logits=a*x+b
            residual=expit(logits)-y
            return (float(np.mean(np.logaddexp(0,logits)-y*logits)+5e-7*a*a),
                    [np.mean(residual*x)+1e-6*a,np.mean(residual)])

        fit=minimize(objective,[1.,0.],method="L-BFGS-B",jac=True,bounds=[(0.,None),(None,None)],
                     options=dict(maxiter=200,ftol=1e-14,gtol=1e-9))
        if not fit.success or not np.isfinite(fit.x).all():
            raise ArithmeticError(f"Platt fit failed fold {k}: {fit.message}")
        a,b=map(float,fit.x)
        probs[test]=expit(a*(raw[test].astype(float)-mu)/sigma+b)
        receipt.append(dict(fold=k,train_pos=pos,train_neg=neg,train_images=int((~test).sum()),
                            heldout_images=int(test.sum()),center=mu,scale=sigma,slope=a,intercept=b,
                            iterations=fit.nit,convergence=str(fit.message),
                            heldout=brier_ece(probs[test],labels[test])))
    return probs,receipt


def inherited(prev):
    results=defaultdict(list)
    for name in ("full","siglip-checks"):
        base=prev/name
        published=json.loads((P3/f"evidence/{name}-runtime.json").read_bytes())["batches"]
        for entry in published:
            path=base/entry["file"]
            if digest(path)!=entry["sha256"]:
                raise ValueError(f"changed NEXT-003 checkpoint: {path}")
            for r in read_rows(path):
                if r["k"]==4 and r["family"] in {"top","fixed_vit"}:
                    results[r["model"],"own" if r["family"]=="top" else "fixed_vit",r["t"]].append(r)
    for t in range(3):
        results["vit","fixed_vit",t]=results["vit","own",t]
    return results


def units(rows):
    all_bundles={(r["id"],tuple(sorted(r["q"]))) for r in rows}
    eligible=set()
    hidden=set()
    events=0
    for r in rows:
        key=(r["id"],tuple(sorted(r["q"])))
        if all(x is not None and x<=1 for x in r["single"]):
            eligible.add(key)
            if r["l0"] is None or r["l0"]>1:
                hidden.add(key)
                events+=1
    return dict(images=len({r["id"] for r in rows}),bundles=len(all_bundles),bundle_budget_evals=len(rows),
                unique_D=len(eligible),unique_K=len(hidden),events=events)


def run(data,prev,out,smoke):
    start=time.perf_counter()
    out.mkdir(parents=True,exist_ok=False)
    graph,ids,unmodified,labels,scores,receipt=inputs(data,prev)
    dump(out/"inputs.json",receipt)
    keep=list(range(16 if smoke else len(ids)))
    keep_set=set(keep)
    fixed=top4(graph,scores["vit"]["scores"])
    cached=inherited(prev)
    summaries=[]
    tests=[]
    failures=[]
    metrics={}
    hashes={}
    integrated={}
    all_inputs={}
    for model in LOCK["models"]:
        source=scores[model]
        inputs_by_map=dict(crossfit=source["scores"],native=expit(source["logits"].astype(float)),
                           affine=(source["cos"].astype(float)+1)/2)
        try:
            inputs_by_map["platt"],platt_receipt=platt(source["logits"],labels,source["fold_assignment"])
        except (ArithmeticError,ValueError) as exc:
            failures.append(dict(stage="Platt",model=model,message=str(exc)))
            platt_receipt=None
        metrics[model]=dict(platt_train_folds=platt_receipt, maps={})
        for name,p in inputs_by_map.items():
            values,error=lattice(p)
            rank=top4(graph,p)
            if name=="crossfit" and not np.array_equal(values,unmodified[model]):
                raise ArithmeticError("reference crossfit grid drift")
            metrics[model]["maps"][name]=dict(max_quantization_error=error,
                min=float(p.min()),max=float(p.max()),heldout_known=brier_ece(p,labels),
                own_top4_differences_from_crossfit=sum(set(a)!=set(b) for a,b in zip(rank,top4(graph,source["scores"]))))
            np.savez(out/f"{model}-{name}-mapping.npz",ids=ids,mids=graph.mids,scores=p,grid=values)
            all_inputs[model,name]=(values,rank)
    draws=paired_draws(keep)
    for model in LOCK["models"]:
        combined={}
        ref_mid=[r for r in cached[model,"own",1] if r["i"] in keep_set]
        target=marginal(ref_mid)["D"]
        for name in metrics[model]["maps"]:
            phase=time.perf_counter()
            values,rank=all_inputs[model,name]
            full_rows=defaultdict(list)
            max_gap=[max(0,int((values[i,graph.c]-values[i,graph.p]-graph.d).max())) for i in keep]
            equal_tau=int((sorted(max_gap)[target-1]+1)//2) if target else 0
            for i in keep:
                if time.perf_counter()-start>LOCK["stop"]["cpu_seconds_per_stage"]:
                    raise TimeoutError("calibration wall limit; completed files preserved")
                state=Scores(graph,values[i])
                allowed=(state.gap>equal_tau,state.gap>2*equal_tau)
                state.by_budget[equal_tau]=tuple(tuple(zip(state.p[a].tolist(),state.c[a].tolist())) for a in allowed)
                for track,query in (("own",rank[i]),("fixed_vit",fixed[i])):
                    for t,tau in enumerate((*TAUS,equal_tau)):
                        if name=="crossfit" and (model,track,t) in cached:
                            continue
                        full_rows[track,t].append(trial(state,ids[i],i,query,t,tau))
            for track in LOCK["tracks"]:
                aggregate=[]
                for t,tau in enumerate((*TAUS,equal_tau)):
                    past=name=="crossfit" and (model,track,t) in cached
                    rows=[r for r in cached[model,track,t] if r["i"] in keep_set] if past else full_rows[track,t]
                    if len(rows)!=len(keep):
                        raise ValueError("unexpected calibration evaluation size")
                    combined[name,track,t]=rows
                    if t<3:
                        aggregate.extend(rows)
                    check=marginal(rows)
                    if t==3 and check["D"]!=sum(g<=2*equal_tau for g in max_gap):
                        raise ArithmeticError("equal coverage D disagrees with background path limit")
                    if not past:
                        for r in audit_pick(rows,2 if smoke else 10,(model,name,track,t)):
                            try:
                                reference(graph,r,values[r["i"]])
                                tests.append(dict(model=model,mapping=name,track=track,t=t,id=r["id"],l0=r["l0"]))
                            except ArithmeticError as exc:
                                failures.append(dict(stage="independent",model=model,mapping=name,track=track,error=str(exc),row=r))
                    contrast=paired(rows,draws,combined["crossfit",track,t]) if name!="crossfit" and t<3 else None
                    summaries.append(dict(model=model,mapping=name,track=track,t=t,tau=tau/SCALE,
                                          target_D_at_tau20=target if t==3 else None,reused=past,
                                          **check,paired_vs_crossfit=contrast))
                    path=out/f"{model}-{name}-{track}-tau{t}.jsonl.gz"
                    save_rows(path,rows)
                    hashes[path.name]=digest(path)
                integrated[f"{model}/{name}/{track}"]=units(aggregate)
            print(f"calibration {model}/{name}: {len(keep)} images x 2 query modes x 4 budgets; {time.perf_counter()-phase:.2f}s",flush=True)
    comparisons=[]
    for model in ("rn50","siglip"):
        for name in metrics[model]["maps"]:
            for t in range(3):
                a=list(read_rows(out/f"{model}-{name}-fixed_vit-tau{t}.jsonl.gz"))
                b=list(read_rows(out/f"vit-{name}-fixed_vit-tau{t}.jsonl.gz"))
                comparisons.append(dict(model=model,map=name,t=t,vs="vit same fixed query",**paired(a,draws,b)))
    dump(out/"summary.json",dict(cells=summaries,totals=integrated,metrics=metrics,
                                same_fixed_query_cross_model=comparisons,hashes=hashes,failures=failures,
                                checks=len(tests), seconds=time.perf_counter()-start))
    dump(out/"checks.json",dict(tests=tests,failures=failures))
    if any(r["stage"]=="independent" for r in failures):
        raise ArithmeticError("calibration audit failed; records preserved")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for arg in ("data","prev","out"):
        p.add_argument(f"--{arg}",type=Path,required=True)
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    run(a.data,a.prev,a.out,a.smoke)
