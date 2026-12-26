"""Check saved inputs and scores independently of the generator; export compact evidence."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import shutil

import numpy as np

from cohort import csv_rows, image_info, write_json
from prepare import digest


def checked_cohort(root, out):
    keys = csv_rows(root / "cohort-keys.csv")
    ids = [r["ImageID"] for r in keys]
    mids = (root / "mid-order.txt").read_text(encoding="utf8").splitlines()
    allocation = csv_rows(root / "openimages_sample3000/strata_allocation.csv")
    quotas = {r["stratum"]: int(r["quota"]) for r in allocation}
    ranked = csv_rows(root / "openimages_sample3000/candidate_rankings_41620.csv")
    expected = [r["ImageID"] for r in ranked if int(r["candidate_rank"]) <= quotas[r["stratum"]]]
    records = json.loads((root / "cohort-images.json").read_bytes())
    if (len(set(ids)) != 3000 or ids != expected or len(records) != len(ids)
            or Counter(r["stratum"] for r in keys) != quotas):
        raise ValueError("cohort differs from initial pinned quotas or ordering")
    metadata = {r["ImageID"]: r for r in csv_rows(root / "papers/validation-images-with-rotation.full.csv")}
    for i, (record, key) in enumerate(zip(records, keys)):
        iid = key["ImageID"]
        if int(key["row"]) != i or any(record[k] != key[k] for k in ("ImageID", "sha256", "license", "source")):
            raise ValueError(f"key and image receipt disagree at row {i}")
        raw = (root / "images" / (iid + ".jpg")).read_bytes()
        if (len(raw) != record["bytes"] or sha256(raw).hexdigest() != record["sha256"]
                or image_info(raw) != record["dimensions"] or metadata[iid]["License"] != record["license"]):
            raise ValueError(f"image or license differs from receipt: {iid}")
    with (root / "papers/class-descriptions-boxable.csv").open(encoding="utf-8-sig", newline="") as f:
        expected_mids, names = zip(*csv.reader(f))
    if mids != list(expected_mids):
        raise ValueError("unexpected MID order")
    lookup = {(r["ImageID"], r["LabelName"]): int(r["Confidence"]) for r in csv_rows(
        root / "papers/validation-annotations-human-imagelabels-boxable.csv")}
    expected_labels = np.array([[lookup.get((i, m), -1) for m in mids] for i in ids], dtype=np.int8)
    with np.load(root / "labels.npz", allow_pickle=False) as data:
        if (list(data["ids"]) != ids or list(data["mids"]) != mids
                or not np.array_equal(data["labels"], expected_labels)
                or not np.array_equal(data["known"], expected_labels != -1)):
            raise ValueError("mismatched saved mask, labels or axes")
    fields = ("ImageID", "stratum", "candidate_rank", "source", "url", "final_url", "sha256", "bytes",
              "width", "height", "license", "original_rotation")
    with (out / "images.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows((item[field] if field not in {"width", "height"}
                          else item["dimensions"][int(field == "height")] for field in fields)
                         for item in records)
    attempts = json.loads((root / "cohort-attempts.json").read_bytes())
    write_json(out / "image-retries.json", [r for r in attempts if r["attempts"] or r["status"] != "ok"])
    return ids, mids, list(names)


def check_scores(root, out, axes):
    ids, mids, names = axes
    image_ids = json.loads((root / "image-smoke-images.json").read_bytes())
    smoke_ids = [r["ImageID"] for r in image_ids]
    if len(set(smoke_ids)) != 16 or not set(smoke_ids) <= set(ids):
        raise ValueError("smoke rows are not a unique subset of the full cohort")
    evidence = {}
    for model, backbone in (("vit", "ViT-B/32"), ("rn50", "RN50")):
        cosines = {}
        for mode, rows in (("single", smoke_ids[:1]), ("smoke", smoke_ids), ("full", sorted(ids))):
            name = f"{model}-{mode}"
            folder = root / "predictions" / name
            receipt = json.loads((folder / "summary.json").read_bytes())
            path = folder / "scores.npz"
            if (receipt["backbone"] != backbone or receipt["mode"] != mode
                    or digest(path) != receipt["scores_sha256"]):
                raise ValueError(f"invalid receipt or artifact digest: {name}")
            with np.load(path, allow_pickle=False) as data:
                cos = data["cos"]
                if (list(data["ids"]) != rows or list(data["mids"]) != mids or list(data["names"]) != names
                        or cos.shape != (len(rows), len(mids)) or not np.isfinite(cos).all()
                        or not np.array_equal(data["logits"], cos * receipt["logit_scale"])):
                    raise ValueError(f"unusable raw scores or axes: {name}")
                cosines[mode] = cos
                result = dict(rows=len(rows), columns=len(mids), logits_rederived=True)
                if mode != "single":
                    permutation = np.random.default_rng(2027).permutation(len(rows))
                    folds = np.argsort(permutation) % 5
                    scores = data["scores"]
                    if len(receipt["folds"]) != 5 or not np.array_equal(data["fold_assignment"], folds):
                        raise ValueError(f"bad saved folds: {name}")
                    reconstructed = np.empty_like(scores)
                    for k, fold in enumerate(receipt["folds"]):
                        test = folds == k
                        clean = cos[~test]
                        if (fold["fold"], fold["n_train"], fold["n_test"], fold["mu"], fold["sigma"]) != (
                            k, int((~test).sum()), int(test.sum()), float(clean.mean()), float(clean.std())
                        ):
                            raise ValueError(f"fold fit differs from training complement: {name}/{k}")
                        reconstructed[test] = 1 / (1 + np.exp(-(cos[test] - fold["mu"]) / fold["sigma"]))
                    error = float(np.max(np.abs(scores - reconstructed)))
                    expected_rows = [{"row": str(i), "ImageID": iid, "fold": str(folds[i])}
                                     for i, iid in enumerate(rows)]
                    if (error != 0 or not np.all((scores > 0) & (scores < 1))
                            or csv_rows(folder / "rows.csv") != expected_rows):
                        raise ValueError(f"calibration or row manifest differs: {name}")
                    result.update(reconstruction_max_abs_error=error, held_out_by_fold=np.bincount(folds).tolist())
                    shutil.copyfile(folder / "rows.csv", out / f"{name}-rows.csv")
            evidence[name] = result
            shutil.copyfile(folder / "summary.json", out / f"{name}.json")
        full_rows = {iid: i for i, iid in enumerate(sorted(ids))}
        evidence[model] = dict(
            single_to_smoke_cos_max_abs_delta=float(np.max(np.abs(cosines["single"] - cosines["smoke"][:1]))),
            smoke_to_full_cos_max_abs_delta=float(np.max(np.abs(
                cosines["smoke"] - cosines["full"][[full_rows[iid] for iid in smoke_ids]]))))
    return evidence


def main(root, out):
    out.mkdir(parents=True, exist_ok=True)
    axes = checked_cohort(root, out)
    scores = check_scores(root, out, axes)
    copies = ("cohort-keys.csv", "mid-order.txt", "cohort-summary.json", "image-smoke-summary.json",
              "image-smoke-images.json", "openimages_sample3000/strata_allocation.csv")
    for name in copies:
        shutil.copyfile(root / name, out / Path(name).name)
    files = ["labels.npz", "cohort-images.json", "cohort-attempts.json", "image-smoke-attempts.json", *copies]
    files += [f"predictions/{m}-{k}/scores.npz" for m in ("vit", "rn50") for k in ("single", "smoke", "full")]
    artifacts = {name: dict(sha256=digest(root / name), bytes=(root / name).stat().st_size) for name in files}
    write_json(out / "verification.json", dict(image_decode_sha_license_checks=len(axes[0]),
                                               labels_and_mask_rebuilt=True, scores=scores,
                                               local_artifacts=artifacts))
    print(f"Verified {len(axes[0])} images, label mask and all six saved score artifacts.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    main(args.root, args.out)
