"""Fix cohort, analysis choices and input identities before opening any outcomes."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path

RUN = Path(__file__).resolve().parent
PREV = RUN.parent / "QARC-NEXT-003"
PREV2 = RUN.parent / "QARC-NEXT-002"


def seed(key, salt):
    return sha256(f"{salt}:{key}".encode()).hexdigest()


def main(out):
    with (PREV2 / "evidence/cohort-keys.csv").open(encoding="utf8", newline="") as f:
        keys = list(csv.DictReader(f))
    groups = defaultdict(list)
    for r in keys:
        groups[r["stratum"]].append(r)
    if len(groups) != 91 or len({r["ImageID"] for r in keys}) != 3000:
        raise ValueError("unexpected original stratum counts")
    remaining = 300 - len(groups)
    total = len(keys) - len(groups)
    product = {s: remaining * (len(items)-1) for s, items in groups.items()}
    quota = {s: 1 + v//total for s, v in product.items()}
    for s in sorted(groups, key=lambda s: (-(product[s] % total), s))[:300-sum(quota.values())]:
        quota[s] += 1
    sample = [(s, row) for s in sorted(groups) for row in
              sorted(groups[s], key=lambda r: seed(r["ImageID"], "20261228-jpeg"))[:quota[s]]]
    sample.sort(key=lambda r: r[1]["ImageID"])
    smoke = set(sorted((r["ImageID"] for _, r in sample), key=lambda i: seed(i, "20261228-smoke"))[:16])
    manifest = out / "jpeg-sample.csv"
    with manifest.open("x", encoding="utf8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(("ImageID", "stratum", "population", "sample", "source", "sha256", "smoke"))
        w.writerows((r["ImageID"], s, len(groups[s]), quota[s], r["source"], r["sha256"],
                     int(r["ImageID"] in smoke)) for s, r in sample)
    check = json.loads((PREV2 / "evidence/verification.json").read_bytes())["local_artifacts"]
    sig = json.loads((PREV / "evidence/siglip-full-summary.json").read_bytes())
    protocol = dict(task="QARC-NEXT-004", scope="exploratory, no formal v2 or formal M6",
                    baseline="b3fd61ffc270b4ad469c193ee186e6b1c47f90ab", task_revision="cbc094f",
                    calibration_ref="NEXT-003 five-fold clean-only, seed 2027",
                    input_sha256={**{f: check[f]["sha256"] for f in ("labels.npz", "predictions/vit-full/scores.npz",
                              "predictions/rn50-full/scores.npz")}, "siglip": sig["npz_sha256"]},
                    source_assets={name: sha256(path.read_bytes()).hexdigest() for name, path in {
                        "next2_verification": PREV2/"evidence/verification.json",
                        "next2_cohort_keys": PREV2/"evidence/cohort-keys.csv",
                        "next2_weights_hierarchy": PREV2/"evidence/public-source.json",
                        "next3_protocol": PREV/"protocol.json", "next3_input": PREV/"evidence/full-inputs.json",
                        "next3_cpu_solver": PREV/"diagnose.py", "next3_baseline": PREV/"repair.py",
                        "next3_audited_ceiling": PREV/"evidence/baselines-m5.json",
                        "next3_siglip": PREV/"evidence/siglip-full-summary.json"}.items()},
                    epsilon="0.10", tau=["0.15", "0.20", "0.30"], k=4, delta_l0=1, delta_l1=["0.15","0.30"],
                    models=["vit", "rn50", "siglip"], tracks=["own", "fixed_vit"],
                    quantization="reuse NEXT-003 exact lattice. Round newly mapped values to nearest multiple of 2^-40, ties to even. Rank mapped scores before rounding; tie MID ascending.",
                    maps=dict(crossfit="reuse per-image scores and results when query matches",
                              native="sigmoid of saved scaled/biased raw logits, float64",
                              affine="(cosine + 1)/2; bounded score with no probability interpretation",
                              platt="fit pooled positive-slope logistic to raw logits on known cells of other 4 folds. Fit mean/std with training cells, coefficient L2 1e-6; min 30 positive and 30 negative; no class weights; Brier and 10 equal-width bins on held-out known cells"),
                    equal_coverage="for model-specific crossfit tau=.20 D target, find smallest lattice tau admitting at least that D on each map. For k=4, each pair has a singleton outside it, so D iff all-background maximum positive path gap <= 2*tau. Do not interpolate ties; report achieved counts.",
                    metrics="N all evaluated images; D all singleton L0<=1; K within D joint L0>1 or infeasible. Report K/N, D/N, K/D, finite-only, joint infeasible, exact L1 threshold status where scheduled.",
                    bootstrap=dict(draws=2000, seed=20261227, cluster="ImageID", ci="percentile paired full and common-D; Wilson 95% marginal"),
                    boundary=dict(families=["top-8","threshold","random","antichain","shared_ancestor","shared_descendant"],
                                  models=["vit","rn50"], top4="reuse certified results", exact="reuse eligible NEXT-003 raw rows (verify hashes)",
                                  LP_subset="3 feasible and 1 infeasible per model/family/tau, fixed hash order; also audit each observed unexpected state"),
                    independent="10 SHA-ordered cases per calibration cell; 4 boundary cases per baseline cell; JPEG 2 SHA-ordered cases per cell; all mismatches preserved; exact archived full graph enumeration",
                    jpeg=dict(qualities=[90,50,20], models=["vit","rn50"],
                              library="Pillow 13.0.0, libjpeg-turbo 3.2.0", rgb="convert RGB without EXIF transpose, same pixel orientation as NEXT-002; no EXIF copied to re-encode",
                              args=dict(subsampling=2, optimize=False, progressive=False),
                              cohorts=dict(n=300, strata=91, smoke=16, seed="20261228-jpeg", smoke_seed="20261228-smoke",
                                  allocation="one each; remaining 209 Hamilton by remaining capacity; stable SHA-256 order within stratum; weight N_h/n_h",
                                  sample_file=manifest.name, sample_sha256=sha256(manifest.read_bytes()).hexdigest(),
                                  fallback_count=Counter(r["source"] for _,r in sample).get("v4-thumbnail",0)),
                              clean_gate="raw cosine max difference <= 0.0005 and original score ranks audited; exact clean rows from NEXT-002 for both comparisons; reprediction used as gate",
                              calibrator="same model and original image's clean fold parameters; no fitting on JPEG data"),
                    domain_preflight=dict(max_public_audio_clips=16, record="FSD50K eval only, ambient non-musical CC0 sound effects with approved metadata; ordered hash; do not fetch archive if no range access", model="MIT AST f826b80d28226b62986cc218e5cec390b1096902"),
                    stop=dict(gpu_seconds_per_stage=900, cpu_seconds_per_stage=1800, public_asset_seconds_per_request=250,
                              retain_errors=True, on="hash mismatch, smoke gate failure or wall limit; continue separate tracks"))
    body = (json.dumps(protocol,indent=2,ensure_ascii=False)+"\n").encode()
    (out / "protocol.json").open("xb").write(body)
    print(f"Protocol SHA256 {sha256(body).hexdigest()}; sample SHA256 {protocol['jpeg']['cohorts']['sample_sha256']}; {Counter(r['source'] for _,r in sample)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args().out)
