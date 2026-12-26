"""Create the write-once protocol before accessing any new image pixels."""
import argparse
from datetime import datetime, UTC
import json
from pathlib import Path
import subprocess

from guard import P2, P3, P4, P5, RUN, checked, csv_rows, digest, identity_hash, keyed, read, source_files


def main(assets, local_out):
    path = RUN / "protocol.json"
    if path.exists() or (local_out / "protocol.json").exists():
        raise FileExistsError("Protocol is already frozen")
    sources = source_files(assets)
    actual = {key: digest(value) for key, value in sources.items() if value.exists()}
    old_lock = read(P5 / "protocol.json")["input_sha256"]
    assert actual["validation_labels"] == old_lock["validation_labels"]
    assert actual["hierarchy"] == old_lock["hierarchy"]
    assert actual["old_manifest"] == old_lock["exploration_ids"]
    index = read(P5 / "evidence/artifact-index.json")["assets"]["audio-retry"]
    for key, file in (("audio_media", "analysis-media.json"),
                      ("fit_audio_media", "fit-media.json"),
                      ("audio_outcomes", "analysis-outcomes.jsonl.gz")):
        assert actual[key] == index[file]["sha256"]
    verification = read(P2 / "evidence/verification.json")["local_artifacts"]
    for key, file in (("old_vit", "predictions/vit-full/scores.npz"),
                      ("old_rn50", "predictions/rn50-full/scores.npz"), ("old_labels", "labels.npz")):
        assert actual[key] == verification[file]["sha256"]
    sig = read(P3 / "evidence/siglip-full-summary.json")
    assert actual["old_siglip"] == sig["npz_sha256"]
    test = keyed(
        ({"id": r["id"], "sha256": r["sha256"]}
         for r in csv_rows(P5 / "evidence/holdout-full-test-manifest.csv")), "id"
    )
    assert len(test) == 3000
    old_inputs = read(P4 / "protocol.json")
    protocol = {
        "task": "QARC-NEXT-006",
        "created_utc": datetime.now(UTC).isoformat(),
        "base_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=RUN, text=True).strip(),
        "scope": "New official validation fitting only; cached OLD_3000_EXPLORATORY inference only",
        "test_access": "ID + SHA-256 identity projection only. No test pixels, labels, predictions, metrics or tuning.",
        "test_identity_only_sha256": identity_hash(test),
        "input_sha256": actual,
        "inherited_protocol_sha256": {p.name: digest(p / "protocol.json") for p in (P3, P4, P5)},
        "frozen_prior_artifacts": {
            "fit_manifest_source": "NEXT-005 published validation manifest",
            "reconstruction_reference": "NEXT-002/003 archived score metadata",
            "prior_outcome_and_mapping_inventory": old_inputs.get("input_sha256"),
        },
        "inference": {
            "model_order": ["vit", "rn50", "siglip"], "device": "cuda",
            "smoke_first_sorted_ids": 16, "fit_n": 1000, "batch": 16, "decode_workers": 3,
            "batch_absolute_tolerance": {"cos": 0.0001, "logits": 0.01},
            "siglip_forward_absolute_tolerance": 0.0001,
            "torch_tf32": False, "precision": "OpenAI CLIP pinned model defaults, SigLIP float32; float32 cosine and logits",
            "clip_source": read(P2 / "evidence/public-source.json")["official_clip"],
            "clip_weights": read(P2 / "evidence/public-source.json")["weights"],
            "siglip_revision": sig["revision"], "siglip_files": sig["model_files"],
            "clip_prompt": "a photo of a {lowercase class name}", "siglip_prompt": sig["prompt"],
            "implementation_sha256": {p.name: digest(p) for p in
                                      (RUN / "guard.py", RUN / "infer.py", RUN / "freeze.py")},
        },
        "calibration": {
            "standardized": "sigma((cos-mean)/std), pooled all fitting images and all 601 MID cells, population variance ddof=0 and float64 accumulator; same estimand as historical float32 fold reductions",
            "platt": "raw native logits standardized using only explicitly positive and negative label cells, pooled images/MIDs; unknown excluded; population variance",
            "optimizer": "L-BFGS-B analytic gradient, init [1,0], slope>=0, intercept free, maxiter 200, ftol=1e-14, gtol=1e-9; mean logistic loss + 5e-7*slope^2",
            "native": "sigmoid(logits)",
            "affine": "(cos+1)/2",
            "fit_only": True,
        },
        "rehearsal": {
            "epsilon": ".10", "tau": [".15", ".20", ".30"], "delta_l0": 1, "k": [1, 4],
            "query": ["own", "fixed_vit_old_crossfit"],
            "maps": ["old_crossfit", "independent_standardized", "old_crossfit_platt",
                     "independent_platt", "native", "affine"],
            "mid_tie_break": "ascending lexicographic MID",
            "bootstrap": {"clusters": "ImageID", "draws": 2000, "seed": 20261227},
            "audit": "at least 30 deterministic sampled states per primary candidate cell (3 models x 2 query modes x 3 budgets, k=4); investigate every anomaly",
            "selection": "No result-dependent inclusion, cutoffs, budgets or author approval",
        },
        "audio": {"cluster": "uploader group", "contrasts": "all previous matched k/tau/query cells",
                  "bootstrap_draws": 2000, "seed": 20261227, "no_new_media_access": True},
        "stop": [
            "Stop affected model/lane at missing, wrong or overlapping input; preserve completed checkpoints.",
            "Fail on nonfinite/misaligned score axes, unsupported optimizer convergence, invalid solver witness, or independent mismatch.",
            "Resume verified same-protocol batches. No replacement outside the locked fit cohort. No unattended formal execution.",
        ],
        "approval": "pending",
    }
    raw = json.dumps(protocol, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    local_out.mkdir(parents=True, exist_ok=True)
    for target in (path, local_out / "protocol.json"):
        with target.open("x", encoding="utf8") as stream:
            stream.write(raw)
    print(path, digest(path), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    main(args.assets, args.out)
