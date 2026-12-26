"""Reconstruct the prior clip-paired intervals and add uploader-cluster sensitivity."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import time

import numpy as np

from guard import P5, RUN, checked, digest, dump, read, source_files
from reference006 import contingency
from statistics006 import bootstrap, counts, paired


def main(assets, out):
    started = time.perf_counter()
    cfg = read(RUN / "protocol.json")
    records = source_files(assets)
    frozen = cfg["input_sha256"]
    media = read(checked(records["audio_media"], frozen["audio_media"]))["rows"]
    fitting = read(checked(records["fit_audio_media"], frozen["fit_audio_media"]))["rows"]
    for key in ("id", "source_group", "source_pcm_sha256", "uploader_group"):
        if {r[key] for r in media} & {r[key] for r in fitting}:
            raise ValueError(f"Prior fitting and analysis overlap for {key}")
    if len(media) != 300 or len(fitting) != 100 or len({r["id"] for r in media}) != 300:
        raise ValueError("Unexpected development audio cohort")
    clusters = [r["uploader_group"] for r in media]
    sizes = Counter(clusters)
    row_groups = defaultdict(dict)
    with gzip.open(checked(records["audio_outcomes"], frozen["audio_outcomes"]), "rt", encoding="utf8") as stream:
        for line in stream:
            r = json.loads(line)
            if media[r["i"]]["id"] != r["id"]:
                raise ValueError("Clip ID and original row index disagree")
            for track in r["tracks"]:
                key = (r["mapping"], r["k"], r["t"], track)
                if r["i"] in row_groups[key]:
                    raise ValueError(f"Repeated clip in audio cell: {key}")
                row_groups[key][r["i"]] = r
    grouped = bootstrap(clusters)
    # The prior report sampled 300 individual positions with rng.choice. Use the
    # same draw and convert to multiplicities, without using the legacy paired code.
    picks = np.random.default_rng(20261227).choice(300, (2000, 300), replace=True)
    weights = np.zeros(picks.shape, dtype=np.float32)
    np.add.at(weights, (np.arange(len(picks))[:, None], picks), 1)
    by_clip = weights, np.arange(300)
    prior = {(r["k"],r["t"],r["track"]):r for r in read(P5 / "evidence/audio-paired.json")["cells"]}
    results = []
    if len(sizes) != 235 or len(row_groups) != 36:
        raise ArithmeticError("Unexpected uploader or analysis cell count")
    for k, t, track in sorted(prior):
        new, old = ([row_groups[name,k,t,track][i] for i in range(300)]
                    for name in ("standardized", "native"))
        clip = paired(new, old, by_clip)
        uploader = paired(new, old, grouped, independent_units=False)
        reconstruction = contingency(new, old)
        for group in (clip, uploader):
            if any(group[key] != val for key, val in reconstruction.items()):
                raise ArithmeticError("Audio paired count reconstruction differs")
        previous = prior[k,t,track]
        for this, formerly in (("difference_common_D","difference_common_D"),
                               ("difference_K_D","difference_new_minus_comparator")):
            if clip[this]["defined_draws"] != previous[formerly]["defined_draws"] or not np.allclose(
                    clip[this]["ci95"], previous[formerly]["ci95"], rtol=0, atol=1e-12):
                raise ArithmeticError(f"Original clip bootstrap differs: {k}/{t}/{track}/{this}")
        pair_d = [g for g, a, b in zip(clusters,new,old,strict=True)
                  if all(x in (0,1) for x in a["single"]+b["single"])]
        results.append(dict(k=k,t=t,track=track, old=counts(old), new=counts(new),
                            common_D_uploader_count=len(set(pair_d)),
                            clip=clip, uploader=uploader))
    dump(out / "audio-cluster-review.json", {
        "scope": "FSD50K DEVELOPMENT EXPLORATION", "original_resampling_unit": "individual clip",
        "new_resampling_unit": "uploader with all clips per selected cluster",
        "within_pair_dependence_preserved": True, "clips": len(media), "uploaders": len(sizes),
        "uploader_size_distribution": dict(sorted(Counter(sizes.values()).items())),
        "fitting_analysis_intersection": 0, "bootstrap_seed": 20261227, "draws": 2000,
        "prior_intervals_verified": 2*len(results),
        "implementation_sha256": digest(Path(__file__)), "seconds": time.perf_counter()-started,
        "audio_pixels_or_samples_loaded": False, "cells": results})
    print(len(results), "audio cells; old clip CIs reconstructed and uploader cluster CIs added", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    main(args.assets, args.out)
