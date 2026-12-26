"""Run external-image L0 under both action domains and recheck by exhaustive edge propagation."""
import argparse
from collections import Counter, defaultdict
from graphlib import TopologicalSorter
from hashlib import sha256
import gzip
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.special import expit

from acquire import hash_file, output_json
from score import checked, locked_inputs, read, verify_commit

RUN=Path(__file__).resolve().parent
P3,P6=(RUN.parent/f"QARC-NEXT-{i:03d}" for i in (3,6))
sys.path.insert(0,str(P3))
sys.path.insert(0,str(P6))
from diagnose import EPS, SCALE, TAUS, Graph, Hierarchy, Scores
from repair import greedy
from reference006 import contingency, reconstruct
from statistics006 import bootstrap, counts, paired

MAPS=("standardized","native")
CELLS=((4,1),(1,1),(8,1),(4,0),(4,2))


class ExternalGraph(Graph):
    """Same solver interface, with the external DAG validated independently."""
    def __init__(self,g):
        self.mids=tuple(r["id"] for r in g["nodes"])
        self.n=len(self.mids)
        ix={v:i for i,v in enumerate(self.mids)}
        if len(ix)!=self.n:
            raise ValueError("Duplicate stable taxonomy IDs")
        edges=sorted((ix[r["parent"]],ix[r["child"]]) for r in g["edges"])
        if any(p==c for p,c in edges) or len(set(edges))!=len(edges) or not edges:
            raise ValueError("Malformed external hierarchy edges")
        self.ep,self.ec=np.array(edges,dtype=np.intp).T
        incoming=defaultdict(list)
        for p,c in edges:
            incoming[c].append(p)
        order=tuple(TopologicalSorter({v:incoming[v] for v in range(self.n)}).static_order())
        self.reference=Hierarchy(self.n,[(p,c,".10") for p,c in edges])
        distances=[(p,c,int(d*SCALE)) for p in range(self.n)
                   for c,d in self.reference.distances(p).items() if p!=c]
        self.p,self.c,self.d=np.array(distances,dtype=np.int64).T
        self.dist={(p,c):d for p,c,d in distances}
        self.comparable=[set() for _ in self.mids]
        self.lex=np.argsort(np.argsort(np.array(self.mids)))
        self.components=np.arange(self.n)
        ip=Counter(self.ec.tolist())
        degree=Counter(self.ep.tolist()+self.ec.tolist())
        for p,c in edges:
            self.components[self.components==self.components[c]]=self.components[p]
        for p,c,d in distances:
            self.comparable[p].add(c)
            self.comparable[c].add(p)
        depths=[0]*self.n
        for v in order:
            for p in incoming[v]:
                depths[v]=max(depths[v],depths[p]+1)
        levels=defaultdict(list)
        for p,c in edges:
            levels[depths[p]].append((p,c))
        self.layers=[np.array(levels[i],dtype=np.intp).T for i in sorted(levels)]
        # Rebuild reverse constraints by a different topological index.
        ranks={v:i for i,v in enumerate(order)}
        self.reverse_edges=tuple(sorted(edges,key=lambda edge:ranks[edge[1]],reverse=True))
        self.topology=dict(nodes=self.n,direct_edges=len(edges),reachable_pairs=len(distances),
                           roots=self.n-len(ip),weak_components=len(set(self.components)),
                           multi_parent=sum(d>1 for d in ip.values()),
                           isolated=sum(degree[v]==0 for v in range(self.n)),
                           max_depth=max(depths),acyclic=True)


class DirectOracle:
    def __init__(self,graph,grid):
        self.g,self.s=graph,grid

    def enumerate(self,query,tau,legacy):
        k=len(query)
        released=(np.arange(1<<k,dtype=np.uint16)[:,None] &
                  (1<<np.arange(k,dtype=np.uint16))[None,:])!=0
        low_background=np.clip(self.s-tau,0,SCALE)
        high_background=np.clip(self.s+tau,0,SCALE)
        low=np.broadcast_to(low_background,(len(released),self.g.n)).copy()
        high=np.broadcast_to(high_background,(len(released),self.g.n)).copy()
        low[:,query]=np.where(released,low_background[query] if legacy else 0,self.s[query])
        high[:,query]=np.where(released,high_background[query] if legacy else SCALE,self.s[query])
        for parent,child in self.g.reverse_edges:
            np.maximum(low[:,parent],low[:,child]-EPS,out=low[:,parent])
        feasible=np.all(low<=high,axis=1)
        sizes=released.sum(axis=1)
        return (int(sizes[feasible].min()) if feasible.any() else None),feasible

    def check_witness(self,row,query,tau,legacy,feasible):
        n,edits,witness = row
        if n is None:
            if np.any(feasible):
                raise ArithmeticError("Matching falsely reported no feasible release set")
            return
        bit=sum(1<<query.index(v) for v in edits)
        if not feasible[bit] or witness is None:
            raise ArithmeticError("Chosen matching set lacked independent feasibility")
        for v,(initial,repaired) in enumerate(zip(self.s,witness,strict=True)):
            allowed = tau if v not in query or legacy else SCALE
            if repaired<0 or repaired>SCALE or abs(int(initial)-int(repaired))>allowed:
                raise ArithmeticError("Witness violated independently reconstructed box")
            if v in query and (initial!=repaired)!=(v in edits):
                raise ArithmeticError("Witness has wrong edit set")
        if any(witness[c]-witness[p]>EPS for p,c in self.g.reverse_edges):
            raise ArithmeticError("Witness violated original edge")


def match(state,query,tau,legacy):
    n,edits=state.l0(query,tau,legacy)
    witness=None if n is None else state.g.witness(*state.bounds(query,edits,tau,legacy=legacy))
    return n,edits,witness


def status_row(iid,query,k,tau,legacy,opt,singles,oracle_ok):
    n,edits,witness=opt
    return dict(id=iid,k=k,t=tau,q=query,l0=n,edits=edits,single=singles,
                status="evaluated",old_tau_capped=legacy,oracle_checked=oracle_ok,
                displayed_witness=None if witness is None else [int(witness[v]) for v in query])


def independent(graph,grid,cur,query,updated,limited,delta):
    oracle=DirectOracle(graph,grid)
    result={}
    for row,witness,is_old in ((cur,updated,False),(cur["legacy"],limited,True)):
        val,ok=oracle.enumerate(query,delta,is_old)
        singleton=[oracle.enumerate([v],delta,is_old)[0] for v in query]
        oracle.check_witness(witness,query,delta,is_old,ok)
        if row["l0"]!=val or row["single"]!=singleton:
            raise ArithmeticError(f"Exact subset or singleton differs: {row}, {val}, {singleton}")
        result["legacy" if is_old else "revised"]=sum(1<<i for i,flag in enumerate(ok) if flag)
    return result


def baseline_case(graph,state,query,tau,ref,row,methods,model,mapping):
    conflicts=[dict(parent=graph.mids[a],child=graph.mids[b],excess_grid=int(d))
               for (a,b),d in sorted(state.conflicts.items())
               if a in query or b in query]
    return dict(model=model,map=mapping,id=row["id"],k=row["k"],tau=tau/SCALE,
                query=[graph.mids[i] for i in query],baseline=methods,actual_optimum=row["l0"],
                edits=[graph.mids[i] for i in row["edits"]],
                feasible_subset_bitset=sum(1<<i for i,v in enumerate(ref) if v),
                query_scores={graph.mids[i]:int(state.s[i])/SCALE for i in query},
                full_grid_scores_sha256=sha256(state.s.tobytes()).hexdigest(),
                incident_path_conflicts=conflicts)


def summarize_timing(per,load_ms,graph_ms,arctime,scoring):
    gpu_load={}
    for r in scoring["first_112_batch_timing"]:
        gpu_load.update(r["read_decode_per_id_ms"])
    for p in per:
        p["read_decode_image_ms"]=gpu_load[p["id"]]
    columns=("read_decode_image_ms","matching_setup_ms","singletons_ms","joint_ms",
             "independent_ms","baseline_ms","write_ms","whole_cpu_ms")
    summary={k:dict(p50=float(np.quantile([p[k] for p in per],.5)),
                    p95=float(np.quantile([p[k] for p in per],.95)),
                    mean=float(np.mean([p[k] for p in per]))) for k in columns}
    return dict(first_n=len(per),cohort_order="first 100 in preregistered SHA order",
                analysis_npz_load_ms=load_ms,hierarchy_construction_ms=graph_ms,
                load_model_and_text_seconds=scoring["model_load_and_text_encode_seconds"],
                image_inference_throughput_per_second=scoring["shape"][0]/scoring["seconds"],
                solver_total_seconds=arctime,cpu_throughput_first_100_images_per_second=1000*len(per)/
                sum(p["whole_cpu_ms"] for p in per),slowest=sorted(per,key=lambda p:-p["whole_cpu_ms"])[:5],
                per_id=per,segments_ms=summary)


def main(args):
    start=time.perf_counter()
    clock=lambda:time.perf_counter_ns()/1e6
    protocol,g,manifest=locked_inputs()
    verify_commit(args.freeze_commit,protocol)
    h=hash_file(RUN/"protocol.json")
    p=args.out/f"{args.model}-analysis"
    receipt=read(p/"summary.json")
    params=read(args.out/f"{args.model}-fit/parameters.json")
    if (receipt["protocol_sha256"]!=h or params["inputs"]["protocol_sha256"]!=h or
            receipt["freeze_commit"]!=args.freeze_commit or params["model"]!=args.model
            or receipt["model"]!=args.model or receipt["role"]!="analysis"):
        raise ValueError("Unfrozen score or fitting parameter provenance")
    tick=clock()
    with np.load(checked(p/"scores.npz",receipt["scores_sha256"]),allow_pickle=False) as raw:
        ids,mids=raw["ids"].tolist(),raw["mids"].tolist()
        cosine,logits=raw["cos"],raw["logits"]
    load_ms=clock()-tick
    if (ids!=[r["id"] for r in manifest if r["role"]=="analysis"] or
            mids!=[r["id"] for r in g["nodes"]] or cosine.shape!=(len(ids),len(mids)) or
            logits.shape!=cosine.shape or not np.isfinite(cosine).all() or not np.isfinite(logits).all()):
        raise ValueError("Selected analysis scores have an alien or nonfinite row/column axis")
    tick=clock()
    graph=ExternalGraph(g)
    graph_ms=clock()-tick
    dst=args.out/f"{args.model}-mechanism"
    dst.mkdir(exist_ok=True)
    path=dst/"rows.jsonl.gz"
    if path.exists():
        raise FileExistsError(f"Existing mechanism records {path}; use a fresh analysis directory")
    row_groups=defaultdict(list)
    per=[]
    anomalies,examples,examples_keys=[],[],set()
    defects,precision_bounds=[],{}
    epoch_maps={"standardized":expit((cosine.astype(float)-params["center"])/params["scale"]),
                "native":expit(logits.astype(float))}
    ranks={k:np.lexsort((np.broadcast_to(graph.lex,v.shape),-v),axis=1)[:,:8] for k,v in epoch_maps.items()}
    grids={name:np.rint(np.ldexp(v,40)).astype(np.int64)*25 for name,v in epoch_maps.items()}
    for name,values in epoch_maps.items():
        precision_bounds[name]=float(np.max(np.abs(values-grids[name]/SCALE)))
    with path.open("wb") as file,gzip.GzipFile(filename="",mode="wb",fileobj=file,mtime=0) as stream:
        for i,iid in enumerate(ids):
            case_start=clock()
            sums=defaultdict(float)
            for mapping in MAPS:
                grid=grids[mapping][i]
                t=clock()
                state=Scores(graph,grid)
                gap=grid[graph.c]-grid[graph.p]-graph.d
                sums["matching_setup_ms"]+=clock()-t
                for k,t_index in CELLS:
                    delta=TAUS[t_index]
                    query=ranks[mapping][i,:k].tolist()
                    boundary=bool(any(np.any(np.abs(gap-v)<=25) for v in (0,delta,2*delta)))
                    try:
                        t=clock()
                        s1=state.singletons(query,delta,False)
                        s2=state.singletons(query,delta,True)
                        sums["singletons_ms"]+=clock()-t
                        t=clock()
                        updated=match(state,query,delta,False)
                        limited=match(state,query,delta,True)
                        sums["joint_ms"]+=clock()-t
                        primary=k==4 and t_index==1
                        revised=status_row(iid,query,k,t_index,False,updated,s1,primary)
                        previous=status_row(iid,query,k,t_index,True,limited,s2,primary)
                        revised.update(mapping=mapping,legacy=previous)
                        if ((limited[0] is not None and (updated[0] is None or updated[0]>limited[0])) or
                                any(old is not None and (new is None or new>old)
                                    for new,old in zip(s1,s2,strict=True))):
                            raise ArithmeticError("Wider edit-domain optimum exceeded old optimum")
                        if k==1 and (s1!=[updated[0]] or s2!=[limited[0]]):
                            raise ArithmeticError("Singleton joint optimum mismatch")
                        if primary:
                            t=clock()
                            revised["enumerated_feasible_subset_masks"]=independent(
                                graph,grid,revised,query,updated,limited,delta)
                            sums["independent_ms"]+=clock()-t
                        if boundary:
                            revised["boundary"]=True
                            revised["status"]="numerical_unresolved"
                            previous["status"]="numerical_unresolved"
                            anomalies.append(dict(id=iid,map=mapping,k=k,t=t_index,reason="quantization boundary"))
                        if k>1 and not boundary:
                            t=clock()
                            baselines={name:greedy(state,query,delta,confidence=(name=="confidence_order"))
                                       for name in ("greedy","confidence_order")}
                            sums["baseline_ms"]+=clock()-t
                            for name,r in baselines.items():
                                actual=r.get("edits")
                                n=updated[0]
                                if (n is None)!=(actual is None) or (n is not None and len(actual)<n):
                                    raise ArithmeticError("Baseline inconsistent with validated optimum")
                                r["gap"]=None if n is None else len(actual)-n
                            revised["baselines"]=baselines
                            any_gap=any((r["gap"] or 0)>0 for r in baselines.values())
                            unique=(iid,mapping,t_index,tuple(sorted(query)))
                            if any_gap and unique not in examples_keys:
                                oracle=DirectOracle(graph,grid)
                                exact,feasible=oracle.enumerate(query,delta,False)
                                if exact!=updated[0]:
                                    raise ArithmeticError("Baseline counterexample failed exhaustive reference")
                                examples.append(baseline_case(graph,state,query,delta,feasible,revised,baselines,
                                                              args.model,mapping))
                                examples_keys.add(unique)
                        d1=all(v in (0,1) for v in s1)
                        d2=all(v in (0,1) for v in s2)
                        h1=d1 and (updated[0] is None or updated[0]>1)
                        h2=d2 and (limited[0] is None or limited[0]>1)
                        if primary and (h1 or h2) and not boundary:
                            defects.append(dict(id=iid,map=mapping,k=k,t=t_index,revised_K=h1,legacy_K=h2,
                                             revised_D=d1,legacy_D=d2,query=[graph.mids[v] for v in query],
                                             revised_opt=updated[0],legacy_opt=limited[0],
                                             query_score=[int(grid[v])/SCALE for v in query],
                                             witness=revised["displayed_witness"],
                                             exact_subsets=revised["enumerated_feasible_subset_masks"]))
                    except (ArithmeticError,ValueError,TimeoutError) as exc:
                        errors=dict(id=iid,map=mapping,k=k,t=t_index,reason=repr(exc))
                        output_json(dst/"fatal.json",errors)
                        raise
                    t=clock()
                    stream.write((json.dumps(revised,separators=(",",":"),allow_nan=False)+"\n").encode())
                    sums["write_ms"]+=clock()-t
                    row_groups[mapping,k,t_index].append(revised)
            if i<100:
                per.append(dict(id=iid,whole_cpu_ms=clock()-case_start,
                                **{key:sums[key] for key in ("matching_setup_ms","singletons_ms","joint_ms",
                                                            "independent_ms","baseline_ms","write_ms")}))
            if i%512==511 or i==len(ids)-1:
                print(args.model,"mechanism",i+1,"/",len(ids),flush=True)
    runtime=time.perf_counter()-start
    boot=bootstrap(ids)
    cells=[]
    for (mapping,k,t),new in sorted(row_groups.items()):
        old=[r["legacy"] for r in new]
        a,b=counts(new),counts(old)
        pair=paired(new,old,boot)
        if any(a[key]!=v for key,v in reconstruct(new).items()) or any(
                b[key]!=v for key,v in reconstruct(old).items()) or any(
                pair[key]!=v for key,v in contingency(new,old).items()):
            raise ArithmeticError("Independent recomputation of outcome counts failed")
        baseline={}
        for method in ("greedy","confidence_order"):
            ranges=[r["baselines"][method]["gap"] for r in new if "baselines" in r]
            if ranges:
                finite=[v for v in ranges if v is not None]
                baseline[method]=dict(evaluated=len(ranges),finite=len(finite),
                                      suboptimal=sum(v>0 for v in finite),max_gap=max(finite,default=None),
                                      gap_histogram=dict(Counter(finite)))
        cells.append(dict(mapping=mapping,k=k,t=t,tau=TAUS[t]/SCALE,corrected=a,old_tau_capped=b,
                          paired_corrected_minus_old=pair,baseline=baseline,
                          full_joint_subsets_checked=sum(32 for r in new if r["oracle_checked"])))
    scale_pairs=[]
    for k,t in CELLS:
        a,b=row_groups["native",k,t],row_groups["standardized",k,t]
        scale_pairs.append(dict(k=k,t=t,tau=TAUS[t]/SCALE,own_query_changed=sum(set(x["q"])!=set(y["q"])
                                 for x,y in zip(a,b,strict=True)),**paired(a,b,boot)))
    output_json(dst/"summary.json",dict(model=args.model,cohort="COCO-Stuff official val, deduplicated fixed sample",
        rows_sha256=hash_file(path),protocol_sha256=h,analysis_scores_sha256=receipt["scores_sha256"],
        topology=graph.topology,N_assigned=len(ids),cells=cells,own_mapping_sensitivity=scale_pairs,
        anomalies=anomalies,seconds=time.perf_counter()-start,baselines_verified=True,
        greedy_or_confidence_gap_examples=len(examples),hidden_cases=len(defects),quantization_error=precision_bounds,
        reference_method="all 16 release subsets per top-4 at tau=.20 in both action domains for both mappings; all singletons; reverse edge propagation and fresh bound/edge witness checks",
        overlap_claim="second visual data only; pretraining overlap unknown",
        outcome_units=dict(images=len(ids),configured_model_map_query_budget_evaluations=sum(len(v) for v in row_groups.values()),
                           unique_image_bundles=len({(r["id"],tuple(sorted(r["q"]))) for v in row_groups.values() for r in v}))))
    output_json(dst/"counterexamples.json",dict(algorithm_gap_cases=examples,conditional_hidden_cases=defects))
    output_json(dst/"runtime-first100.json",summarize_timing(per,load_ms,graph_ms,runtime,receipt))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--freeze-commit",required=True)
    p.add_argument("--model",choices=("vit","rn50"),required=True)
    main(p.parse_args())
