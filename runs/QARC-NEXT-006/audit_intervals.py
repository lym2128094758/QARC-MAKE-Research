"""Recalculate image bootstrap intervals from independent categorical counts."""
import argparse
from collections import defaultdict
from pathlib import Path
import time

import numpy as np

from guard import MODELS, P5, RUN, checked, digest, dump, read
from rehearse import archive_cell, archived_k1, cell_keys, NEW, read_rows
from reference006 import reconstruct


def level(row):
    if row["status"] != "evaluated":
        return 0
    if row["single"].count(None) or any(v > 1 for v in row["single"]):
        return 1
    return 3 if row["l0"] is None or row["l0"] > 1 else 2


def independent_draws(n):
    sampled = np.random.default_rng(20261227).integers(0, n, (2000,n), dtype=np.int32)
    return np.vstack([np.bincount(row, minlength=n) for row in sampled]).astype(np.float64)


def recalculated_intervals(a, b, multiplicities):
    codes = np.asarray([4*level(x)+level(y) for x,y in zip(a,b,strict=True)])
    # Bootstrap by counts of mutually exclusive 4x4 states, independent of the flags implementation.
    table = multiplicities @ np.eye(16)[codes]
    table = table.reshape((-1,4,4))[:,1:,1:]
    paired_images = table.sum(axis=(1,2))
    new_d, old_d = table[:,1:,:].sum(axis=(1,2)), table[:,:,1:].sum(axis=(1,2))
    new_k, old_k = table[:,2,:].sum(axis=1), table[:,:,2].sum(axis=1)
    same_d = table[:,1:,1:].sum(axis=(1,2))
    delta_same = table[:,2,1] - table[:,1,2]
    with np.errstate(invalid="ignore", divide="ignore"):
        statistics = {
            "difference_K_D": new_k/new_d-old_k/old_d,
            "difference_common_D": delta_same/same_d,
            "difference_D_N": (new_d-old_d)/paired_images,
            "difference_K_N": (new_k-old_k)/paired_images,
        }
    return {k: (np.percentile(v[np.isfinite(v)], [2.5,97.5]).tolist() if np.isfinite(v).any() else None,
                int(np.isfinite(v).sum())) for k,v in statistics.items()}


def main(assets, out):
    start = time.perf_counter()
    archive_receipts = read(P5 / "protocol.json")["prior_mapping_hashes"]
    multiplicities = independent_draws(3000)
    evidence = {}
    for m in MODELS:
        stage = out / "rehearsal" / m
        earlier = read(stage / "summary.json")
        cells = {(c["map"],c["track"],c["k"],c["t"]):c for c in earlier["cells"]}
        contrasts = {(r["map"],r["comparator"],r["track"],r["k"],r["t"]):r for r in earlier["contrasts"]}
        published = {}
        for map_name in NEW:
            receipt = read(stage / f"{map_name}-checkpoint.json")
            published[map_name] = {(track,k,t): v for (track,k,t),v in
                                   zip(cell_keys(),receipt["rows"],strict=True)}
        checked_cells, checked_intervals, empty = 0, 0, 0
        max_ci_error = 0.
        for track, k, t in cell_keys():
            records = {}
            for name in sorted({key[0] for key in cells}):
                if name in published:
                    info = published[name][track,k,t]
                    rows = list(read_rows(checked(stage/info["file"],info["sha256"])))
                else:
                    rows = archive_cell(assets, archive_receipts, m,name,track,t)
                    rows = rows if k == 4 else archived_k1(rows)
                stats = reconstruct(rows)
                received = cells[name,track,k,t]
                if stats != {key:received[key] for key in stats}:
                    raise ArithmeticError(f"Independent audit failed {m}/{name}/{track}/{k}/{t}")
                checked_cells += 1
                records[name] = rows
            for (a,b,q,size,ti), r in contrasts.items():
                if (q,size,ti) != (track,k,t):
                    continue
                ci = recalculated_intervals(records[a],records[b],multiplicities)
                for key,(interval,n) in ci.items():
                    prior = r[key]
                    if prior["defined_draws"] != n or (prior["ci95"] is None) != (interval is None):
                        raise ArithmeticError(f"Bootstrap missingness mismatch {m}/{a}/{b}/{key}")
                    if interval is not None:
                        error = max(abs(left-right) for left,right in zip(interval,prior["ci95"],strict=True))
                        max_ci_error = max(max_ci_error,error)
                        if error > 1e-12:
                            raise ArithmeticError(f"Bootstrap interval mismatch {m}/{a}/{b}/{key}: {error}")
                    else:
                        empty += 1
                    checked_intervals += 1
        evidence[m] = dict(cells=checked_cells, interval_fields=checked_intervals,
                           all_undefined_intervals=empty, max_abs_interval_error=max_ci_error)
        print(m,evidence[m],flush=True)
    dump(out / "independent-summary-audit.json", {
        "scope":"OLD_3000_EXPLORATORY", "models":evidence, "elapsed_seconds":time.perf_counter()-start,
        "bootstrap_comparison":"categorical count table with independently reconstructed cluster draws",
        "source_sha256":digest(Path(__file__)), "protocol_sha256":digest(RUN/"protocol.json")})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    main(args.assets,args.out)
