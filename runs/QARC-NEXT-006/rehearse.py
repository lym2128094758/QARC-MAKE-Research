"""Run the frozen confirmation workflow on cached old exploration scores only."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time

import numpy as np

from calibrate import metrics, transform
from guard import MODELS, P4, P5, RUN, checked, digest, dump, manifests, read, source_files
from reference006 import contingency, enumerate_l0, reconstruct
from statistics006 import bootstrap, counts, paired

sys.path.insert(0, str(P4))
from common import SCALE, TAUS, Scores, audit_pick, lattice, load, read_rows, save_rows, trial

ARCHIVED = {"old_crossfit": "crossfit", "old_crossfit_platt": "platt", "native": "native", "affine": "affine"}
NEW = ("independent_standardized", "independent_platt")
TRACKS = ("own", "fixed_vit")
COMPARISONS = (("independent_standardized", "old_crossfit"), ("independent_platt", "old_crossfit_platt"),
               ("independent_platt", "old_crossfit"), ("native", "old_crossfit"), ("affine", "old_crossfit"))


def rank(graph, values):
    return np.lexsort((np.broadcast_to(graph.lex, values.shape), -values), axis=1)[:, :4]


def check_cell(rows, ids, cohort, k, budget):
    if len(rows) != len(ids):
        raise ValueError("Cell lost observations")
    for i, (r, iid) in enumerate(zip(rows, ids, strict=True)):
        q = r["q"]
        if (r["id"] != iid or r["i"] != i or iid not in cohort or r["t"] != budget or
                r["k"] != k or len(q) != k or len(set(q)) != k or
                any(type(v) is not int or not 0 <= v < 601 for v in q) or len(r["single"]) != k):
            raise ValueError(f"Stale or unbound cached row: {iid}")
        if r["status"] == "evaluated" and any(v not in (0, 1, None) for v in r["single"]):
            raise ValueError(f"Invalid singleton state: {iid}")


def archive_cell(assets, previous, model, map_name, track, index):
    name = f"{model}-{ARCHIVED[map_name]}-{track}-tau{index}.jsonl.gz"
    path = assets / "QARC-NEXT-004/calibration-full" / name
    return list(read_rows(checked(path, previous[name]["sha256"])))


def archived_k1(rows):
    results = []
    for r in rows:
        label, optimum = r["q"][0], r["single"][0]
        results.append({key: r[key] for key in ("id", "i", "t", "status")} |
                       dict(k=1, q=[label], single=[optimum], l0=optimum,
                            edits=[label] if optimum == 1 else [], derived="archived_first_singleton"))
    return results


def footprint(rows):
    index = {(r["id"], tuple(sorted(r["q"]))) for r in rows if r["status"] == "evaluated"}
    return len(index)


def main(args):
    start = time.perf_counter()
    config = read(RUN / "protocol.json")
    protocol_id = digest(RUN / "protocol.json")
    checked(args.out / "protocol.json", protocol_id)
    _, members = manifests(args.assets, config)
    m, model = args.model, args.model
    old_files = source_files(args.assets)
    pre = config["input_sha256"]
    old_npz = checked(old_files[f"old_{m}"], pre[f"old_{m}"])
    siglip = checked(old_files["old_siglip"], pre["old_siglip"])
    graph, ids, _, labels, receipt = load(args.assets / "public-rebuild-v1", siglip)
    if list(ids) != sorted(members["old_exploration"]) or set(ids) & set(members["official_test"]):
        raise ValueError("Rehearsal input is not the exact old cohort")
    params_file = args.out / f"{model}-parameters.json"
    params_doc = read(params_file)
    if params_doc["protocol_sha256"] != protocol_id or params_doc["outcome"] != "fit-only":
        raise ValueError("Fitting parameters are not from this independent fit")
    fit_receipt = read(args.out / f"{model}-full/summary.json")
    if params_doc["model"] != model or params_doc["score_sha256"] != fit_receipt["scores_sha256"]:
        raise ValueError("Fitting parameter provenance mismatch")
    with np.load(old_npz, allow_pickle=False) as matrix, np.load(old_files["old_vit"], allow_pickle=False) as vit:
        if (list(matrix["ids"]) != list(ids) or list(matrix["mids"]) != list(graph.mids) or
                list(vit["ids"]) != list(ids) or list(vit["mids"]) != list(graph.mids)):
            raise ValueError("Old inference axes differ from solver axes")
        cos, raw, crossfit, fixed_vit = matrix["cos"], matrix["logits"], matrix["scores"], vit["scores"]
    previous_dir = args.assets / "QARC-NEXT-004/calibration-full"
    archives = read(P5 / "protocol.json")["prior_mapping_hashes"]
    if args.smoke:
        ids, labels, cos, raw, crossfit, fixed_vit = (
            a[:16] for a in (ids, labels, cos, raw, crossfit, fixed_vit))
    mapped = transform(cos, raw, params_doc["parameters"])
    mapped["old_crossfit"] = crossfit
    map_file = f"{m}-platt-mapping.npz"
    with np.load(checked(previous_dir / map_file, archives[map_file]["sha256"]), allow_pickle=False) as p:
        if list(p["ids"][:len(ids)]) != list(ids) or list(p["mids"]) != list(graph.mids):
            raise ValueError("Archived Platt scores use a different row or MID axis")
        mapped["old_crossfit_platt"] = p["scores"][:len(ids)]
    fit_id = digest(params_file)
    fixed = rank(graph, fixed_vit)
    groups = tuple(ids)
    resampling = bootstrap(groups)
    stage = args.out / ("rehearsal-smoke" if args.smoke else "rehearsal") / model
    stage.mkdir(parents=True, exist_ok=True)
    cells, data, audits, problems = [], {}, [], []
    for map_name, probability in mapped.items():
        map_start = time.perf_counter()
        grid, max_error = lattice(probability)
        ranking = rank(graph, probability)
        # Each independent map uses its own fit; both query tracks share the same integer score grid.
        raw_cells = defaultdict(list)
        if map_name in NEW:
            key = stage / f"{map_name}-checkpoint.json"
            tag = dict(protocol_sha256=protocol_id, parameters_sha256=fit_id, old_scores_sha256=pre[f"old_{m}"],
                       implementation_sha256=digest(Path(__file__)), n=len(ids))
            if key.is_file():
                completed = read(key)
                if completed["binding"] != tag:
                    raise ValueError(f"Checkpoint binding differs: {key}")
                for (track, k, t), info in zip(cell_keys(), completed["rows"], strict=True):
                    raw_cells[track, k, t] = list(read_rows(checked(stage / info["file"], info["sha256"])))
            else:
                for i, (iid, vals) in enumerate(zip(ids, grid, strict=True)):
                    state = Scores(graph, vals)
                    gaps = vals[graph.c]-vals[graph.p]-graph.d
                    for t, tau in enumerate(TAUS):
                        # A gap within one two-score quantization allowance can change strict feasibility.
                        boundary = bool(any(np.any(np.abs(gaps-v) <= 25) for v in (0, tau, 2*tau)))
                        for track, rr in (("own",ranking[i]), ("fixed_vit",fixed[i])):
                            r = trial(state, iid, i, rr, t, tau)
                            r["boundary"] = boundary
                            raw_cells[track,4,t].append(r)
                            derived = archived_k1([r])[0]
                            derived.update(derived="verified_first_singleton", boundary=boundary)
                            raw_cells[track,1,t].append(derived)
                stored = []
                for track, k, t in cell_keys():
                    rows = raw_cells[track,k,t]
                    path = stage / f"{map_name}-{track}-k{k}-tau{t}.jsonl.gz"
                    save_rows(path, rows)
                    stored.append(dict(file=path.name, sha256=digest(path)))
                dump(key, dict(binding=tag, rows=stored))
        for track, k, t in cell_keys():
            if map_name in NEW:
                records = raw_cells[track,k,t]
            elif k == 4:
                records = archive_cell(args.assets, archives, model, map_name, track, t)[:len(ids)]
            else:
                records = archived_k1(data[map_name,track,4,t])
            check_cell(records, ids, members["old_exploration"], k, t)
            expected = ranking if track == "own" else fixed
            if any(r["q"] != expected[i,:k].tolist() for i, r in enumerate(records)):
                raise ValueError(f"Cached query ranking drift: {model}/{map_name}/{track}/{k}/{t}")
            result = counts(records)
            independent = reconstruct(records)
            if any(result[name] != val for name, val in independent.items()):
                raise ArithmeticError(f"Independent denominator mismatch: {m}/{track}/{k}/{t}")
            cells.append(dict(map=map_name, track=track, k=k, t=t, tau=TAUS[t]/SCALE,
                              evidence="new solvers" if map_name in NEW else "verified cached outcomes", **result))
            data[map_name,track,k,t] = records
            if k != 4 or map_name not in NEW:
                continue
            audit_rows = {r["id"]: r for r in audit_pick(records, 3 if args.smoke else 30,
                                                        (m,map_name,track,t))}
            audit_rows.update({r["id"]: r for r in records if r["boundary"]})
            for r in audit_rows.values():
                try:
                    subset = grid[r["i"]]
                    opt, tested, feasible = enumerate_l0(graph.reference, subset, r["q"], TAUS[t], SCALE,
                                                        r["edits"] if r["l0"] is not None else None, exhaust=True)
                    singles = [enumerate_l0(graph.reference, subset, [v], TAUS[t], SCALE)[0] for v in r["q"]]
                    audit = dict(map=map_name, track=track, t=t, id=r["id"], opt=opt, released=r["edits"],
                                 tested_subsets=tested, verifier_witness=feasible, singletons=singles)
                    audits.append(audit)
                    if (opt != r["l0"] or singles != r["single"] or
                            (opt is not None and not feasible)):
                        problems.append(dict(issue="Independent solver mismatch", row=r, audit=audit))
                except Exception as exc:
                    problems.append(dict(issue=type(exc).__name__, message=str(exc), row=r))
        print(f"{m} {map_name}: {len(ids)} images, {len(cells)} aggregate cells, {time.perf_counter()-map_start:.2f}s",
              flush=True)
    contrasts = []
    for new, old in COMPARISONS:
        for track, k, t in cell_keys():
            a, b = data[new,track,k,t], data[old,track,k,t]
            diff = paired(a, b, resampling)
            independent = contingency(a,b)
            if any(diff[name] != val for name,val in independent.items()):
                raise ArithmeticError(f"Independent transition mismatch: {m}/{new}/{old}/{track}/{k}/{t}")
            contrasts.append(dict(map=new, comparator=old, track=track, k=k, t=t, **diff))
    dump(stage / "audits.json", dict(audits=audits, problems=problems))
    dump(stage / "summary.json", {
        "model": m, "scope": "OLD_3000_EXPLORATORY", "confirmation_eligible": False, "smoke": args.smoke,
        "protocol_sha256": protocol_id, "params_sha256": fit_id, "implementation_sha256": digest(Path(__file__)),
        "N": len(ids), "official_test_score_evaluations": 0, "graph": receipt["topology"],
        "unknown_old_label_cells": int((labels == -1).sum()), "known_only_metrics_on_old_exploration": {
            k: metrics(v, labels) for k, v in mapped.items()},
        "cells": cells, "contrasts": contrasts, "independent_enumerations": len(audits),
        "problems": problems, "eval_units": sum(c["N"] for c in cells),
        "unique_cross_configuration_bundles": footprint(r for bucket in data.values() for r in bucket),
        "wall_seconds": time.perf_counter()-start, "bootstrap": config["rehearsal"]["bootstrap"],
    })
    if problems:
        raise ArithmeticError(f"Independent solver found {len(problems)} discrepancies")


def cell_keys():
    for track in TRACKS:
        for t in range(len(TAUS)):
            for k in (4, 1):
                yield track, k, t


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--smoke", action="store_true")
    main(parser.parse_args())
