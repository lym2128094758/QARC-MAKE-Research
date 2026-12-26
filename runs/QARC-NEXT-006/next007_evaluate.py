"""Future NEXT-007 prevalence evaluator for separately approved, verified score artifacts."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import sys
import time

from confirmation_gate import check_config
from guard import P4, RUN, checked, digest, dump, manifests, read
from statistics006 import counts


def unresolved_bounds(k,d,pending):
    if not pending:
        return None if not d else [k/d,k/d]
    return [k/(d+pending),(k+pending)/(d+pending)]


def main(args):
    # Keep the authorization check ahead of every data-path operation.
    config, status = check_config(args.config, execute=args.execute)
    if not status["official_execution_enabled"]:
        print(status, flush=True)
        return
    if not all((args.assets, args.score_receipt, args.scores, args.parameters, args.out)):
        raise ValueError("An authorized run requires approved score receipt, scores, parameters and output")
    import numpy as np
    from calibrate import transform

    sys.path.insert(0, str(P4))
    from common import SCALE, Scores, lattice, trial
    from diagnose import Graph, hierarchy

    start = time.perf_counter()
    protocol = read(RUN / "protocol.json")
    _, memberships = manifests(args.assets, protocol)
    official_ids = sorted(memberships["official_test"])
    attestation = read(args.score_receipt)
    if (attestation.get("status") != "verified" or attestation.get("split") != "official_test" or
            attestation.get("identity_sha256") != protocol["test_identity_only_sha256"] or
            attestation.get("approved_configuration_sha256") != status["configuration_sha256"] or
            attestation.get("engine") != "clip-vit-b32-fp32-tf32-off" or
            attestation.get("role") != "evaluation_only" or
            attestation.get("batch_check_pass") is not True):
        raise ValueError("Evaluation score attestation does not match the signed configuration")
    expected_weight = protocol["inference"]["clip_weights"]["ViT-B/32"]["sha256"]
    if attestation.get("weights_sha256") != expected_weight:
        raise ValueError("Official score receipt model weight mismatch")
    lock = config["lock"]
    params = read(checked(args.parameters, lock["parameters_sha256"]))
    if params["model"] != "vit" or params["protocol_sha256"] != lock["protocol_sha256"]:
        raise ValueError("Calibration parameters do not belong to the frozen fitting lane")
    with np.load(checked(args.scores, attestation["scores_sha256"]), allow_pickle=False) as npz:
        ids, mids = npz["ids"].tolist(), npz["mids"].tolist()
        cos, logits = npz["cos"], npz["logits"]
    axis = RUN.parent / "QARC-NEXT-002/evidence/mid-order.txt"
    expected_mids = checked(axis, protocol["input_sha256"]["mid_order"]).read_text(encoding="utf8").splitlines()
    if ids != official_ids or mids != expected_mids or cos.shape != (3000,601) or logits.shape != cos.shape:
        raise ValueError("Official score axes are not the frozen official test identities and class order")
    if (cos.dtype != np.float32 or logits.dtype != np.float32 or
            not np.isfinite(cos).all() or not np.isfinite(logits).all() or
            np.max(np.abs(cos)) > 1.00001 or not np.array_equal(
                cos * attestation["logit_scale"] + attestation["logit_bias"], logits)):
        raise ValueError("Official score ABI violates factorization or finite float32 constraints")
    graph_src = args.assets / "public-rebuild-v1/papers/bbox_labels_600_hierarchy.json"
    links, topology = hierarchy(checked(graph_src, protocol["input_sha256"]["hierarchy"]), set(mids))
    graph = Graph(mids, links)
    value = transform(cos, logits, params["parameters"])["independent_standardized"]
    integer, error = lattice(value)
    ordered = np.lexsort((np.broadcast_to(graph.lex,value.shape),-value), axis=1)[:,:4]
    tau = SCALE//5
    args.out.mkdir(parents=True,exist_ok=False)
    rows = []
    failure_counts = Counter()
    for i, (iid, grid, query) in enumerate(zip(ids,integer,ordered,strict=True)):
        gaps = grid[graph.c]-grid[graph.p]-graph.d
        boundary = bool(any(np.any(np.abs(gaps-v) <= 25) for v in (0,tau,2*tau)))
        try:
            if boundary:
                raise ArithmeticError("quantized_gap_within_two_score_error")
            row = trial(Scores(graph,grid), iid,i,query,1,tau)
        except (ValueError,ArithmeticError,TimeoutError) as exc:
            row = dict(id=iid,i=i,q=query.tolist(),k=4,single=[],l0=None,status="unresolved",
                       reason=str(exc),error=type(exc).__name__)
            failure_counts[str(exc)] += 1
        rows.append(row)
    target = args.out/"per-image.jsonl.gz"
    with gzip.open(target,"wt",encoding="utf8") as stream:
        for row in rows:
            stream.write(json.dumps(row,allow_nan=False)+"\n")
    total = counts(rows)
    unresolved = len(ids)-total["N"]
    dump(args.out/"prevalence.json",dict(
        formal_scope="fixed_accessible_deduplicated_cohort",
        configuration_sha256=status["configuration_sha256"], input_score_sha256=attestation["scores_sha256"],
        fit_parameters_sha256=lock["parameters_sha256"], per_image_sha256=digest(target),
        total_allocated=len(ids), unresolved=unresolved, problems=dict(failure_counts), topology=topology,
        primary_K_D=total["K_D"]["rate"] if not unresolved else None,
        partial_identification_K_D=unresolved_bounds(total["K"],total["D"],unresolved),
        ratio_summary=total, wilson_scope="reference calculation only, no survey inference",
        max_quantization_error=error, seconds=time.perf_counter()-start))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=RUN/"confirmation-candidate.json")
    parser.add_argument("--execute",action="store_true")
    for name in ("assets","score-receipt","scores","parameters","out"):
        parser.add_argument(f"--{name}",type=Path)
    main(parser.parse_args())
