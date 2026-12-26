"""Fixed input paths and an allowlist for NEXT-006. Test metadata is identity-only."""
import csv
import hashlib
import json
import re
from pathlib import Path

RUN = Path(__file__).resolve().parent
P2, P3, P4, P5 = (RUN.parent / f"QARC-NEXT-00{i}" for i in (2, 3, 4, 5))
MODELS = ("vit", "rn50", "siglip")
HEX = re.compile(r"[0-9a-f]+\Z")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".part")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")
    temp.replace(path)


def checked(path, expected):
    if digest(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return path


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def valid_hex(text, size):
    return isinstance(text, str) and len(text) == size and HEX.fullmatch(text)


def keyed(rows, id_key):
    records = {}
    hashes = set()
    for r in rows:
        iid, value = r[id_key], r["sha256"]
        if not valid_hex(iid, 16) or not valid_hex(value, 64):
            raise ValueError("Malformed image identity")
        if iid in records or value in hashes:
            raise ValueError(f"Repeated image ID or byte digest: {iid}")
        records[iid] = value
        hashes.add(value)
    return records


def separated(cohorts):
    for i, (name, a) in enumerate(cohorts.items()):
        for other, b in list(cohorts.items())[i+1:]:
            if set(a) & set(b) or set(a.values()) & set(b.values()):
                raise ValueError(f"Identity overlap: {name} / {other}")


def identity_hash(records):
    return hashlib.sha256("".join(f"{k},{v}\n" for k, v in sorted(records.items())).encode()).hexdigest()


def source_files(assets):
    data = assets / "public-rebuild-v1"
    return {
        "fit_manifest": P5 / "evidence/holdout-full-validation-manifest.csv",
        "old_manifest": P2 / "evidence/cohort-keys.csv",
        "validation_labels": data / "papers/validation-annotations-human-imagelabels-boxable.csv",
        "axis": data / "papers/class-descriptions-boxable.csv",
        "mid_order": P2 / "evidence/mid-order.txt",
        "old_labels": data / "labels.npz",
        "hierarchy": data / "papers/bbox_labels_600_hierarchy.json",
        "old_vit": data / "predictions/vit-full/scores.npz",
        "old_rn50": data / "predictions/rn50-full/scores.npz",
        "old_siglip": assets / "QARC-NEXT-003/siglip-full/scores.npz",
        "audio_media": assets / "QARC-NEXT-005/audio-retry/analysis-media.json",
        "audio_outcomes": assets / "QARC-NEXT-005/audio-retry/analysis-outcomes.jsonl.gz",
        "fit_audio_media": assets / "QARC-NEXT-005/audio-retry/fit-media.json",
        "upstream_plan": Path("E:/CASM/paper-MAKE-E-L0/working-v2/Experiment-Plan-v2.md"),
    }


def manifests(assets, protocol):
    paths = source_files(assets)
    locked = protocol["input_sha256"]
    fit = list(csv_rows(checked(paths["fit_manifest"], locked["fit_manifest"])))
    fit.sort(key=lambda r: r["id"])
    fit_ids = keyed(fit, "id")
    for row in fit:
        iid = row["id"]
        if row["status"] != "verified_unscored" or row["url"] != (
                f"https://open-images-dataset.s3.amazonaws.com/validation/{iid}.jpg"):
            raise ValueError(f"Invalid validation split binding: {iid}")
    old = keyed(csv_rows(checked(paths["old_manifest"], locked["old_manifest"])), "ImageID")
    test = keyed(
        ({"id": r["id"], "sha256": r["sha256"]} for r in
         csv_rows(P5 / "evidence/holdout-full-test-manifest.csv")),
        "id",
    )
    cohorts = {"validation_fit": fit_ids, "old_exploration": old, "official_test": test}
    if {k: len(v) for k, v in cohorts.items()} != dict(validation_fit=1000, old_exploration=3000, official_test=3000):
        raise ValueError("Unexpected count in frozen manifests")
    separated(cohorts)
    if identity_hash(test) != protocol["test_identity_only_sha256"]:
        raise ValueError("Changed test identity projection")
    return fit, cohorts


def allowed_path(root, iid, image_hash, allowed, forbidden):
    if iid in forbidden or not valid_hex(iid, 16) or allowed.get(iid) != image_hash:
        raise ValueError(f"Image outside fitting allowlist: {iid}")
    resolved = root.resolve(strict=True)
    if resolved.name != "validation" or resolved.parent.name != "holdout-full" or any(
        part.casefold() == "test" for part in resolved.parts
    ):
        raise ValueError("Input must use the frozen validation split")
    path = resolved / f"{iid}.jpg"
    if path.resolve(strict=True) != path or not path.is_file():
        raise ValueError(f"Missing or redirected image: {iid}")
    return path


def fit_labels(assets, protocol, fit, mids):
    import numpy as np

    ordered = [r["id"] for r in fit]
    image_index = {iid: i for i, iid in enumerate(ordered)}
    mid_index = {mid: j for j, mid in enumerate(mids)}
    if len(mids) != 601 or len(mid_index) != 601:
        raise ValueError("Unexpected MID axis")
    path = checked(
        source_files(assets)["validation_labels"], protocol["input_sha256"]["validation_labels"]
    )
    y = np.full((len(ordered), len(mids)), -1, dtype=np.int8)
    for row in csv_rows(path):
        i, j = image_index.get(row["ImageID"]), mid_index.get(row["LabelName"])
        if i is None or j is None:
            continue
        if row["Confidence"] not in {"0", "1"} or y[i, j] != -1:
            raise ValueError(f"Invalid or duplicate known label: {ordered[i]} / {mids[j]}")
        y[i, j] = int(row["Confidence"])
    for row, vals in zip(fit, y, strict=True):
        if int(row["pos"]) != (vals == 1).sum() or int(row["neg"]) != (vals == 0).sum():
            raise ValueError(f"Manifest label counts disagree: {row['id']}")
    if ((y == 1).sum(), (y == 0).sum(), (y == -1).sum()) != (3403, 1642, 595955):
        raise ValueError("Unexpected positive, negative and unknown counts")
    return y
