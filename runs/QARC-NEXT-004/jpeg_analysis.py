"""Analyze real JPEG scores without re-fitting the clean calibration."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np

from common import (LOCK, RUN, SCALE, TAUS, Scores, audit_pick, digest, dump, inputs,
                    lattice, marginal, paired, paired_draws, read_csv, reference, save_rows, top4, trial)
from repair import d_and_k, project
from verify_saved import certified_projection


def status(row):
    d,k=d_and_k(row)
    return "K" if k else "D_no_K" if d else "out_of_D"


def weighted(rows, design):
    n=d=k=0.
    for r in rows:
        w=design[r["id"]]
        is_d,is_k=d_and_k(r)
        n+=w
        d+=w*is_d
        k+=w*is_k
    return dict(weight_sum=n,D_over_N=d/n if n else None,K_over_N=k/n if n else None,K_over_D=k/d if d else None)


def run(data,prev,pixels,out):
    start=time.perf_counter()
    out.mkdir(parents=True,exist_ok=False)
    graph,ids,_,labels,full,_=inputs(data,prev)
    idx={i:j for j,i in enumerate(ids)}
    image_stats=json.loads((pixels/"image-receipts.json").read_bytes())
    sample=read_csv(RUN/"jpeg-sample.csv")
    primary={r["ImageID"] for r in sample}
    design={r["ImageID"]:int(r["population"])/int(r["sample"]) for r in sample}
    stats=[]
    checks=[]
    fails=[]
    hashes={}
    for model in ("vit","rn50"):
        path=pixels/f"{model}.npz"
        with np.load(path,allow_pickle=False) as array:
            raw={k:array[k] for k in array.files}
        keys=raw["ids"].tolist()
        if raw["mids"].tolist()!=list(graph.mids) or len(set(keys))!=len(keys) or not set(keys)<=set(ids):
            raise ValueError("JPEG axes differ")
        ix=[idx[i] for i in keys]
        if not np.array_equal(raw["clean_scores"],full[model]["scores"][ix]):
            raise ValueError("JPEG clean reference changed")
        ranks=top4(graph,raw["clean_scores"])
        all_results={}
        draw=paired_draws(ix)
        prime_indices=[idx[i] for i in keys if i in primary]
        prime_draw=paired_draws(prime_indices)
        for q in (0,*LOCK["jpeg"]["qualities"]):
            vals=raw[f"scores{q}"] if q else raw["clean_scores"]
            rank=top4(graph,vals)
            lattice_vals,error=lattice(vals)
            all_rows=[]
            for j,iid in enumerate(keys):
                if time.perf_counter()-start>LOCK["stop"]["cpu_seconds_per_stage"]:
                    raise TimeoutError("JPEG evaluation wall limit")
                state=Scores(graph,lattice_vals[j])
                prior=set(ranks[j])
                own=set(rank[j])
                reference_cos=full[model]["cos"][ix[j]]
                for t,tau in enumerate(TAUS):
                    shared={}
                    for track,query in (("own",rank[j]),("fixed_clean",ranks[j])):
                        row=trial(state,iid,ix[j],query,t,tau)
                        query=row["q"]
                        key=tuple(sorted(query))
                        if key not in shared:
                            proj=project(state,query,tau)
                            try:
                                certified_projection(state,query,tau,proj)
                                if (proj["status"]=="infeasible") != (row["l0"] is None):
                                    raise ValueError("L0/L1 feasibility differs")
                            except (ArithmeticError,ValueError) as exc:
                                fails.append(dict(model=model,quality=q,track=track,stage="certificate",row=row,error=str(exc)))
                            shared[key]=proj
                        row.update(model=model,track=track,quality=q,primary=iid in primary,
                                   known=int(np.count_nonzero(labels[ix[j],query]>=0)),
                                   pos=int(np.count_nonzero(labels[ix[j],query]==1)),
                                   overlap=len(prior&own),cos_mae=float(np.abs(raw[f"cos{q}"][j]-reference_cos).mean()) if q else 0.,
                                   score_mae=float(np.abs(vals[j]-raw["clean_scores"][j]).mean()),
                                   projection=shared[key])
                        all_rows.append(row)
            rows_path=out/f"{model}-q{q}.jsonl.gz"
            save_rows(rows_path,all_rows)
            hashes[rows_path.name]=digest(rows_path)
            id_pos={v:j for j,v in enumerate(keys)}
            for t in range(3):
                for track in ("own","fixed_clean"):
                    rows=[r for r in all_rows if r["t"]==t and r["track"]==track]
                    prime=[r for r in rows if r["primary"]]
                    for r in audit_pick(rows,2,("JPEG",model,q,t,track)):
                        try:
                            j=id_pos[r["id"]]
                            reference(graph,r,lattice_vals[j])
                            checks.append(dict(id=r["id"],model=model,q=q,track=track,t=t,l0=r["l0"]))
                        except ArithmeticError as exc:
                            fails.append(dict(model=model,quality=q,track=track,row=r,stage="reference",error=str(exc)))
                    all_results[q,t,track]=rows
                    clean=all_results[0,t,track]
                    clean_prime=[r for r in clean if r["primary"]]
                    transitions=Counter(f"{status(a)}->{status(b)}" for a,b in zip(clean_prime,prime))
                    stats.append(dict(model=model,quality=q,t=t,tau=LOCK["tau"][t],track=track,
                        primary=marginal(prime),including_thumbnails=marginal(rows),
                        primary_design_weighted=weighted(prime,design),
                        primary_pair=paired(prime,prime_draw,clean_prime) if q else None,
                        including_thumbnails_pair=paired(rows,draw,clean) if q else None,
                        joint_status_transitions=dict(transitions),
                        singleton_D_transitions=dict(Counter(f"{d_and_k(a)[0]}->{d_and_k(b)[0]}" for a,b in zip(clean_prime,prime))),
                        l0_joint_transitions=dict(Counter(f"{a['l0']}->{b['l0']}" for a,b in zip(clean_prime,prime))),
                        a_radius_mean_delta=float(np.mean(delta)) if (delta:=[(b["a2"]-a["a2"])/(2*SCALE) for a,b in zip(clean_prime,prime) if a["a2"] is not None and b["a2"] is not None]) else None,
                        l1_status=dict(Counter(r["projection"]["status"] for r in prime)),
                        l1_thresholds=[dict(Counter(r["projection"]["decision"][k] for r in prime)) for k in (0,1)],
                        known_query_cells=sum(r["known"] for r in prime),positive_query_cells=sum(r["pos"] for r in prime),
                        any_known_query_images=sum(r["known"]>0 for r in prime),mean_own_overlap=float(np.mean([r["overlap"] for r in prime])),
                        same_own_set=sum(r["overlap"]==4 for r in prime),mean_cos_mae=float(np.mean([r["cos_mae"] for r in prime])),
                        mean_score_mae=float(np.mean([r["score_mae"] for r in prime])),rounding_max_abs=error))
            print(f"JPEG outcomes {model}/q{q}: {len(keys)} x 2 tracks x 3 tau",flush=True)
    dump(out/"summary.json",dict(cells=stats,checks=len(checks),failures=fails,hashes=hashes,
                                total_evaluations=sum(c["including_thumbnails"]["N"] for c in stats),
                                score_hashes={m:digest(pixels/f"{m}.npz") for m in ("vit","rn50")},
                                image_receipt_sha256=digest(pixels/"image-receipts.json"),
                                images_changed=sum(r["changed"] for r in image_stats["rows"]),seconds=time.perf_counter()-start))
    dump(out/"checks.json",dict(checks=checks,failures=fails))
    if fails:
        raise ArithmeticError("JPEG certificates or exact checks failed; evidence retained")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for flag in ("data","prev","pixels","out"):
        p.add_argument(f"--{flag}",required=True,type=Path)
    a=p.parse_args()
    run(a.data,a.prev,a.pixels,a.out)
