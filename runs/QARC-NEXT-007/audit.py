"""Independent end-to-end audit for the signed, prevalence-only Open Images run."""
import argparse
from collections import Counter, deque
import csv
from graphlib import TopologicalSorter
import gzip
from hashlib import file_digest, sha256
import json
import math
from pathlib import Path
from statistics import NormalDist
import time

import numpy as np

RUN = Path(__file__).resolve().parent
P2, P5, P6 = (RUN.parent / f"QARC-NEXT-{i:03d}" for i in (2,5,6))
SIGNED = "3139c7d2f810f6cb40d6479097898c96b26530b444cee34f511c9fd35da22cc6"
SCALE = 25 * (1 << 40)
EPS, TAU = SCALE // 10, SCALE // 5


def sha(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def check(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Unexpected artifact SHA-256: {path}")
    return path


def read(path):
    return json.loads(path.read_bytes())


def emit(path, obj):
    temp = path.with_suffix(path.suffix+".part")
    temp.write_bytes((json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+"\n").encode())
    temp.replace(path)


def get_identities(protocol):
    def projection(path, key):
        with path.open(encoding="utf8",newline="") as f:
            pairs = [(r[key],r["sha256"]) for r in csv.DictReader(f)]
        if len(set(i for i,_ in pairs))!=len(pairs) or len(set(h for _,h in pairs))!=len(pairs):
            raise ValueError("Repeated ID or byte identity in published manifest")
        return dict(pairs)

    old = projection(check(P2/"evidence/cohort-keys.csv",protocol["input_sha256"]["old_manifest"]),"ImageID")
    fit = projection(check(P5/"evidence/holdout-full-validation-manifest.csv",
                           protocol["input_sha256"]["fit_manifest"]),"id")
    test = projection(P5/"evidence/holdout-full-test-manifest.csv","id")
    if (len(old),len(fit),len(test)) != (3000,1000,3000):
        raise ValueError("Frozen cohort cardinality drift")
    if len(set(old)|set(fit)|set(test))!=7000 or len(set(old.values())|set(fit.values())|set(test.values()))!=7000:
        raise ValueError("Fitting or exploration cohorts overlap the test")
    signature = "".join(i+","+test[i]+"\n" for i in sorted(test))
    if sha256(signature.encode()).hexdigest()!=protocol["test_identity_only_sha256"]:
        raise ValueError("Official test identity projection differs")
    return sorted(test)


def graph_data(path, mids):
    index = {m:i for i,m in enumerate(mids)}
    n = len(mids)
    pairs = set()
    pending = [read(path)]
    found = set()
    ignored = 0
    while pending:
        doc = pending.pop()
        key = doc["LabelName"]
        found.add(key)
        ignored += len(doc.get("Part",[]))
        for sub in doc.get("Subcategory",[]):
            if key in index and sub["LabelName"] in index:
                pairs.add((index[key],index[sub["LabelName"]]))
            pending.append(sub)
    children = [set() for _ in mids]
    parents = [set() for _ in mids]
    for p,c in pairs:
        children[p].add(c)
        parents[c].add(p)
    order = tuple(TopologicalSorter(dict(enumerate(parents))).static_order())
    pos = {v:i for i,v in enumerate(order)}
    # Only direct edges are used in the feasibility oracle. Distances are
    # calculated separately for the numeric guard and the secondary A receipt.
    reverse = sorted(pairs,key=lambda e:(pos[e[1]],e[0]),reverse=True)
    connections = []
    unseen = set(range(n))
    component = {}
    while unseen:
        anchor = min(unseen)
        work = [anchor]
        unseen.remove(anchor)
        for v in work:
            next_nodes = (children[v]|parents[v])&unseen
            unseen.difference_update(next_nodes)
            work.extend(sorted(next_nodes))
        connections.append(len(work))
        component.update(dict.fromkeys(work,anchor))
    paths = []
    for u in range(n):
        distance = {u:0}
        queue = deque([u])
        while queue:
            p = queue.popleft()
            for v in sorted(children[p]):
                if v not in distance:
                    distance[v] = distance[p]+1
                    queue.append(v)
        paths.extend((u,v,d*EPS) for v,d in sorted(distance.items()) if v!=u)
    facts = dict(vocabulary=n,raw_subcategory_nodes=len(found),edges=len(pairs),
                 roots=sum(not p for p in parents),multiple_parents=sum(len(p)>1 for p in parents),
                 max_indegree=max(map(len,parents)),weak_components=len(connections),
                 isolated=connections.count(1),largest_component=max(connections),
                 is_dag=len(order)==n,ignored_part_links=ignored,
                 vocabulary_nodes_absent_from_subcategory_tree=len(set(mids)-found))
    return reverse,np.array(paths,dtype=np.int64).T,component,facts


def solve_oracle(values, query, direct_edges):
    """Enumerate all 16 joint assignments and both states for each singleton."""
    release_masks = np.arange(16)
    release = ((release_masks[:,None] >> np.arange(4)[None,:]) & 1).astype(bool)
    lower = np.tile(np.maximum(0,values-TAU),(24,1))
    upper = np.tile(np.minimum(SCALE,values+TAU),(24,1))
    lower[:16,query] = np.where(release,0,values[query])
    upper[:16,query] = np.where(release,SCALE,values[query])
    for j,v in enumerate(query):
        fixed = 16+2*j
        lower[fixed,v] = upper[fixed,v] = values[v]
        lower[fixed+1,v],upper[fixed+1,v] = 0,SCALE
    # A feasible child minimum imposes a minimum on its parent. A single
    # reverse-DAG pass provides the componentwise minimum feasible assignment.
    for p,c in direct_edges:
        np.maximum(lower[:,p],lower[:,c]-EPS,out=lower[:,p])
    feasible = (lower<=upper).all(axis=1)
    joint = [int(mask) for mask in release_masks[feasible[:16]]]
    minimum = min((mask.bit_count() for mask in joint),default=None)
    singles = [0 if feasible[i] else 1 if feasible[i+1] else None for i in range(16,24,2)]
    return minimum,singles,joint,lower


def witness_check(values, query, edits, propagated, direct_edges):
    edit_set, query_set = set(edits),set(query)
    if not edit_set <= query_set:
        raise ValueError("Saved edit outside its query bundle")
    if np.any(propagated<0) or np.any(propagated>SCALE):
        raise ValueError("Independent witness exceeded the action domain")
    background = sorted(set(range(len(values)))-query_set)
    if np.any(np.abs(propagated[background]-values[background])>TAU):
        raise ValueError("Independent witness violated a background box")
    if {i for i in query if propagated[i]!=values[i]}!=edit_set:
        raise ValueError("Independent witness and saved changed-anchor set differ")
    if any(propagated[c]-propagated[p]>EPS for p,c in direct_edges):
        raise ValueError("Independent witness violated an original hierarchy edge")


def a_check(row, query, gaps, p, c, components):
    fixed = set(query)
    best, background_tie = 0,False
    represented = {components[v] for v in fixed}
    for a,b,g in zip(p,c,gaps,strict=True):
        if g<=0:
            continue
        anchors = (int(a) in fixed)+(int(b) in fixed)
        if anchors==2:
            return row["a2"] is None and row["a_no_query_component"] is False
        radius = int(g)*(1+anchors)
        independent_component = components[int(a)] not in represented
        if radius>best:
            best,background_tie = radius,independent_component
        elif radius==best:
            background_tie |= independent_component
    return row["a2"]==best and row["a_no_query_component"]==background_tie


def ratio(k,n):
    if not n:
        return dict(numerator=k,denominator=n,rate=None,wilson95=None)
    z = NormalDist().inv_cdf(.975)
    p = k/n
    bottom = 1+z*z/n
    mid = (p+z*z/(2*n))/bottom
    half = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/bottom
    return dict(numerator=k,denominator=n,rate=p,wilson95=[max(0,mid-half),min(1,mid+half)])


def compare_ratio(expected,actual):
    for k in ("numerator","denominator","rate","wilson95"):
        a,b = expected[k],actual[k]
        if k=="wilson95" and a is not None and b is not None:
            consistent = max(abs(x-y) for x,y in zip(a,b,strict=True))<=1e-12
        else:
            consistent = a==b
        if not consistent:
            raise ValueError(f"Independent ratio field {k} differs: {a} vs {b}")


def audited_batch_scores(directory,receipt,ids,mids,cos,raw):
    sizes = []
    for idx, stamp in enumerate(receipt["batch_sha256"]):
        lo,hi = 16*idx,min(16*(idx+1),len(ids))
        p = directory/f"batch-{lo:04}.npz"
        metadata = read(p.with_suffix(".json"))
        if (metadata["sha256"]!=stamp or any(metadata["binding"][key]!=receipt[key] for key in (
                "approved_configuration_sha256","identity_sha256","implementation_sha256","inference_sha256"))):
            raise ValueError(f"Unbound batch receipt: {p}")
        with np.load(check(p,stamp),allow_pickle=False) as shard:
            if (shard["ids"].tolist()!=ids[lo:hi] or shard["mids"].tolist()!=mids or
                    not np.array_equal(shard["cos"],cos[lo:hi]) or not np.array_equal(shard["logits"],raw[lo:hi])):
                raise ValueError(f"Frozen batch did not reproduce merged row order: {p}")
        sizes.append(hi-lo)
    if sum(sizes)!=3000 or len(sizes)!=188:
        raise ValueError("Expected 188 complete verified decode/score shards")
    return sizes


def run(assets, root):
    started = time.perf_counter()
    cfg = read(check(RUN/"approved.json",SIGNED))
    protocol = read(check(P6/"protocol.json",cfg["lock"]["protocol_sha256"]))
    params = read(check(P6/"evidence/vit-parameters.json",cfg["lock"]["parameters_sha256"]))
    if cfg["status"]!="approved" or cfg["formal_results"] is not None or (
        cfg["proposal"]["k"],cfg["proposal"]["epsilon"],cfg["proposal"]["tau"],
        cfg["proposal"]["delta_l0"],cfg["decisions"]["comparison"])!=(4,"0.10","0.20",1,"none"):
        raise ValueError("Approval does not match the single audit specification")
    receipt = read(root/"inference/score-receipt.json")
    summary = read(root/"eval/prevalence.json")
    if (receipt["approved_configuration_sha256"]!=SIGNED or summary["configuration_sha256"]!=SIGNED or
            summary["fit_parameters_sha256"]!=cfg["lock"]["parameters_sha256"] or
            summary["input_score_sha256"]!=receipt["scores_sha256"] or
            receipt["identity_sha256"]!=protocol["test_identity_only_sha256"] or
            receipt["split"]!="official_test" or receipt["refit_performed"] or
            receipt["engine"]!="clip-vit-b32-fp32-tf32-off" or receipt["status"]!="verified"):
        raise ValueError("Score receipt and primary summary differ from upstream approval")
    frozen_revisions = read(RUN/"evidence/provenance.json")["source_files_sha256"]
    for name, stamp in frozen_revisions.items():
        check(P6/name,stamp)
    expected_weight=protocol["inference"]["clip_weights"]["ViT-B/32"]["sha256"]
    if receipt["weights_sha256"]!=expected_weight or receipt["checkpoint_revision"]!=protocol["inference"]["clip_source"]:
        raise ValueError("Unexpected official model identity")
    if not receipt["batch_check_pass"] or any(receipt["batch_check"][k+"_max_abs"]>lim for k,lim in
            protocol["inference"]["batch_absolute_tolerance"].items()):
        raise ValueError("The frozen numerical precision gate failed")
    ids = get_identities(protocol)
    mid_path = check(P2/"evidence/mid-order.txt",protocol["input_sha256"]["mid_order"])
    mids = mid_path.read_text(encoding="utf8").splitlines()
    hierarchy = check(assets/"public-rebuild-v1/papers/bbox_labels_600_hierarchy.json",
                      protocol["input_sha256"]["hierarchy"])
    edges,paths,component,topology = graph_data(hierarchy,mids)
    if topology!=summary["topology"]:
        raise ValueError("Independent taxonomy differs from formal evaluator")
    p,c,d = paths
    npz = check(root/"inference/scores.npz",receipt["scores_sha256"])
    with np.load(npz,allow_pickle=False) as f:
        if f["ids"].tolist()!=ids or f["mids"].tolist()!=mids:
            raise ValueError("Matrix axes do not match independently frozen IDs")
        cos,raw = f["cos"],f["logits"]
    if len(set(mids))!=601 or cos.shape!=(3000,601) or raw.shape!=cos.shape or any(
            v.dtype!=np.float32 or not np.isfinite(v).all() for v in (cos,raw)):
        raise ValueError("Invalid complete score arrays")
    if not np.array_equal(cos*receipt["logit_scale"]+receipt["logit_bias"],raw):
        raise ValueError("Independent cosine-to-logit replay mismatch")
    shard_sizes = audited_batch_scores(root/"inference",receipt,ids,mids,cos,raw)

    calibration = params["parameters"]["standardized"]
    z = (cos.astype(np.float64)-calibration["center"])/calibration["scale"]
    # Alternative sigmoid implementation. The test tolerance and mapped
    # unit stay fixed; interval feasibility is checked on integer coordinates.
    alternate = .5 + .5*np.tanh(z*.5)
    probability = 1/(1+np.exp(-z))
    parity_error = float(np.abs(probability-alternate).max())
    if parity_error>1e-12:
        raise ValueError("Independent mapping reconstruction differs")
    grid = np.rint(probability*(1<<40)).astype(np.int64)*25
    alternative_grid = np.rint(alternate*(1<<40)).astype(np.int64)*25
    affected_grid_rows = int(np.any(grid!=alternative_grid,axis=1).sum())
    adjusted_grid_cells = int(np.count_nonzero(grid!=alternative_grid))
    digest_order = sorted(ids,key=lambda i:sha256(i.encode()).hexdigest())[:30]
    sample = set(digest_order)
    source_rows = check(root/"eval/per-image.jsonl.gz",summary["per_image_sha256"])
    with gzip.open(source_rows,"rt",encoding="utf8") as f:
        rows = list(map(json.loads,f))

    dst = root/"audit"
    dst.mkdir(exist_ok=True)
    failures, detail, anomalous = [], [], []
    aggregate = Counter()
    by_joint, by_support, by_singles = Counter(),Counter(),Counter()
    for i,(iid,r) in enumerate(zip(ids,rows,strict=True)):
        expected_query = sorted(range(601),key=lambda j:(-probability[i,j],mids[j]))[:4]
        if (r["id"],r["i"],r["q"],r["k"])!=(iid,i,expected_query,4):
            failures.append(dict(iid=iid,reason="independent top-four axis/ranking differs",row=r,
                                 proposed_query=expected_query))
            continue
        values = grid[i]
        gaps = values[c]-values[p]-d
        boundary = any(np.any(np.abs(gaps-v)<=25) for v in (0,TAU,2*TAU))
        optimum,single,feasible,witnesses = solve_oracle(values,expected_query,edges)
        if not np.array_equal(values,alternative_grid[i]):
            alt_opt,alt_single,alt_feasible,_ = solve_oracle(alternative_grid[i],expected_query,edges)
            if (alt_opt,alt_single,alt_feasible)!=(optimum,single,feasible):
                failures.append(dict(id=iid,reason="sigmoid one-unit grids change feasibility",
                                     canonical=feasible,alternative=alt_feasible))
        record = dict(id=iid,query=[mids[v] for v in expected_query],finite_optimum=optimum,
                      singletons=single,feasible_subset_bitmask=sum(1<<mask for mask in feasible),
                      stable_sha_sample=iid in sample,independent_boundary=bool(boundary),
                      published_status=r["status"],main_event=None,selected_release=None)
        if r["status"]!="evaluated":
            anomalous.append(dict(record,recorded_reason=r.get("reason")))
            if r.get("reason")=="quantized_gap_within_two_score_error" and not boundary:
                failures.append(dict(id=iid,reason="recorded numerical boundary not independently recovered"))
        else:
            if boundary or optimum!=r["l0"] or single!=r["single"] or not a_check(r,expected_query,gaps,p,c,component):
                failures.append(dict(id=iid,reason="independent L0, singleton, boundary or A check differs",
                                     official=r,audit=record))
            if optimum is not None:
                position = {v:j for j,v in enumerate(expected_query)}
                mask = sum(1<<position[v] for v in r["edits"])
                if mask not in feasible or mask.bit_count()!=optimum:
                    failures.append(dict(id=iid,reason="released subset is not independently optimal",row=r))
                else:
                    try:
                        witness_check(values,expected_query,r["edits"],witnesses[mask],edges)
                        record["selected_release"] = [mids[v] for v in r["edits"]]
                        record["independent_recovered_query_grid"] = witnesses[mask,expected_query].tolist()
                    except ValueError as err:
                        failures.append(dict(id=iid,reason=str(err),row=r))
            eligible = None not in single and max(single)<=1
            event = eligible and (optimum is None or optimum>1)
            record["eligible"] = eligible
            record["main_event"] = event
            aggregate["resolved"] += 1
            aggregate["D"] += eligible
            aggregate["K"] += event
            aggregate["joint_infeasible"] += optimum is None
            aggregate["conditional_joint_infeasible"] += eligible and optimum is None
            aggregate["finite_hidden_events"] += event and optimum is not None
            by_joint[str(optimum)] += 1
            by_support[f"D={int(eligible)}; joint_finite={int(optimum is not None)}"] += 1
            by_singles[str(sum(v is None for v in single))] += 1
        detail.append(record)

    if failures:
        emit(dst/"discrepancies.json",failures)
        raise ArithmeticError(f"{len(failures)} audit discrepancies. Primary release halted.")
    base = summary["ratio_summary"]
    N,D,K = aggregate["resolved"],aggregate["D"],aggregate["K"]
    U = len(ids)-N
    ci = {"D_N":ratio(D,N),"K_N":ratio(K,N),"K_D":ratio(K,D),
          "finite_only":ratio(aggregate["finite_hidden_events"],D-aggregate["conditional_joint_infeasible"])}
    for key,cert in ci.items():
        compare_ratio(cert,base[key])
    for key in ("D","K","joint_infeasible","conditional_joint_infeasible"):
        if aggregate[key]!=base[key]:
            raise ValueError(f"Recomputed {key} differs")
    estimate = K/D if D and not U else None
    bounds = ([K/(D+U),(K+U)/(D+U)] if D+U else None)
    if (base["N"]!=N or summary["unresolved"]!=U or summary["primary_K_D"]!=estimate or
            summary["partial_identification_K_D"]!=bounds):
        raise ValueError("Independent uncertainty/bounds calculation differs")
    cases = dst/"per-image-audit.jsonl.gz"
    with cases.open("wb") as out,gzip.GzipFile(filename="",mode="wb",fileobj=out,mtime=0) as archive:
        for r in detail:
            archive.write((json.dumps(r,separators=(",",":"),allow_nan=False)+"\n").encode())
    report = dict(
        status="PASS",algorithm="independent topo-reverse direct-edge integer enumeration; 16 joint and 8 singleton states per image",
        all_images_checked=len(detail),joint_subsets_checked=16*len(detail),singleton_subsets_checked=8*len(detail),
        independent_boundary_rows=sum(r["independent_boundary"] for r in detail),
        all_K_checked=sum(r["main_event"] is True for r in detail),
        all_joint_infeasible_checked=aggregate["joint_infeasible"],all_unresolved_checked=len(anomalous),
        unresolved_records=anomalous,stable_sha256_imageid_sample_order=digest_order,
        discrepancies=0,score_checkpoint_shards_checked=len(shard_sizes),score_shape=list(cos.shape),
        ordered_image_ids_sha256=sha256(("\n".join(ids)+"\n").encode()).hexdigest(),
        labels_read=False,refit_performed=False,independent_sigmoid_max_abs_error=parity_error,
        alternate_sigmoid_grid_different_cells=adjusted_grid_cells,
        alternate_sigmoid_grid_rows_checked=affected_grid_rows,
        alternate_sigmoid_grid_max_integer_difference=int(np.abs(grid-alternative_grid).max()),
        alternate_grid_changes_l0_or_subset_feasibility=False,
        counts=dict(N=N,D=D,K=K,unresolved=U,joint_infeasible=aggregate["joint_infeasible"],
                    conditional_joint_infeasible=aggregate["conditional_joint_infeasible"]),
        ratios=ci,l0_optimum_histogram=dict(by_joint),joint_finiteness_by_support=dict(by_support),
        images_by_infeasible_singleton_count=dict(by_singles),topology=topology,
        elapsed_seconds=time.perf_counter()-started,per_image_audit_sha256=sha(cases),
        raw_per_image_sha256=sha(source_rows),configuration_sha256=SIGNED,
        score_sha256=receipt["scores_sha256"],audit_implementation_sha256=sha(Path(__file__)))
    emit(dst/"summary.json",report)
    print({k:report[k] for k in ("status","counts","all_images_checked","joint_subsets_checked",
                                  "singleton_subsets_checked","score_checkpoint_shards_checked","elapsed_seconds")})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    run(args.assets,args.out)
