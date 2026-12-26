"""Generate independent public-cohort CLIP scores with the upstream clean-fold rule."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import file_digest, sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from PIL import Image
import torch
import torchvision
from torchvision.transforms import CenterCrop, Compose, InterpolationMode, Normalize, Resize, ToTensor

from cohort import write_json
from prepare import CLIP_REF, WEIGHTS


FOLD_SEED = 2027
NORMALIZE_MEAN = (0.48145466, 0.4578275, 0.40821073)
NORMALIZE_STD = (0.26862954, 0.26130258, 0.27577711)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def calibrate(cos):
    if len(cos) < 5 or not np.isfinite(cos).all():
        raise ValueError("five-fold calibration requires at least five finite rows")
    perm = np.random.default_rng(FOLD_SEED).permutation(len(cos))
    scores = np.empty_like(cos)
    assignment = np.full(len(cos), -1, dtype=np.int8)
    folds = []
    for fold in range(5):
        held_out = perm[fold::5]
        train = np.setdiff1d(perm, held_out)
        mu, sigma = float(cos[train].mean()), float(cos[train].std())
        if not np.isfinite(sigma) or sigma <= 0:
            raise ArithmeticError("degenerate training fold")
        scores[held_out] = 1 / (1 + np.exp(-(cos[held_out] - mu) / sigma))
        assignment[held_out] = fold
        folds.append(dict(fold=fold, n_train=len(train), n_test=len(held_out), mu=mu, sigma=sigma))
    return scores, assignment, folds


def score(opts):
    root = opts.root
    clip_root = root / "openai-clip"
    ref = subprocess.check_output(["git", "-C", str(clip_root), "rev-parse", "HEAD"], text=True).strip()
    if ref != CLIP_REF or subprocess.check_output(
        ["git", "-C", str(clip_root), "status", "--porcelain", "--untracked-files=no"], text=True
    ).strip():
        raise ValueError("incorrect or changed official OpenAI CLIP source")
    sys.path.insert(0, str(clip_root))
    import clip

    device = torch.device(opts.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable in the selected environment")
    if opts.mode == "full":
        records = json.loads((root / "cohort-images.json").read_bytes())
        if len(records) != 3000:
            raise ValueError("full scoring requires the completed 3000-image cohort")
        # A final lexicographic order mirrors the upstream image-name scan.
        records.sort(key=lambda row: row["ImageID"])
    else:
        records = json.loads((root / "image-smoke-images.json").read_bytes())
        required = 1 if opts.mode == "single" else 16
        if len(records) != 16:
            raise ValueError("need all 16 accepted smoke images")
        records = records[:required]
    with (root / "papers/class-descriptions-boxable.csv").open(encoding="utf-8-sig", newline="") as stream:
        mids, names = zip(*csv.reader(stream))
    if len(mids) != 601 or len(set(mids)) != len(mids):
        raise ValueError("unexpected CLIP label space")
    weight_file, expected = WEIGHTS[opts.model]
    weight_path = root / "weights" / weight_file
    if digest(weight_path) != expected:
        raise ValueError("CLIP weight digest mismatch")
    model, _ = clip.load(str(weight_path), device=device, jit=False)
    model.eval()
    pre = Compose([Resize(224, interpolation=InterpolationMode.BICUBIC), CenterCrop(224), ToTensor(),
                   Normalize(NORMALIZE_MEAN, NORMALIZE_STD)])
    prompts = ["a photo of a " + name.lower() for name in names]
    tokens = clip.tokenize(prompts)

    def preprocess(row):
        image_path = root / "images" / (row["ImageID"] + ".jpg")
        raw = image_path.read_bytes()
        if sha256(raw).hexdigest() != row["sha256"]:
            raise ValueError(f"image hash mismatch for {row['ImageID']}")
        with Image.open(BytesIO(raw)) as image:
            return pre(image.convert("RGB"))

    def unit(features):
        features = features.float()
        return features / features.norm(dim=-1, keepdim=True)

    feats = []
    start = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with torch.inference_mode(), ThreadPoolExecutor(max_workers=4) as pool:
        texts = torch.cat([unit(model.encode_text(t.to(device))).cpu()
                           for t in tokens.split(128)])
        for offset in range(0, len(records), opts.batch):
            xs = torch.stack(list(pool.map(preprocess, records[offset:offset+opts.batch]))).to(device)
            feats.append(unit(model.encode_image(xs)).cpu())
            completed = min(offset + opts.batch, len(records))
            if completed == len(records) or completed % (opts.batch * 8) == 0:
                print(f"{opts.model} {opts.mode} {completed}/{len(records)}", flush=True)
        cos = (torch.cat(feats) @ texts.t()).numpy().astype(np.float32)
        scale = float(model.logit_scale.exp().float().cpu())
    logits = (cos * scale).astype(np.float32)
    if not np.isfinite(logits).all() or np.max(np.abs(cos)) > 1.00001:
        raise ArithmeticError("invalid raw outputs")
    ids = [row["ImageID"] for row in records]
    artifact = dict(ids=np.array(ids), mids=np.array(mids), names=np.array(names), cos=cos, logits=logits)
    folds = []
    if opts.mode != "single":
        scores, assignment, folds = calibrate(cos)
        artifact.update(scores=scores, fold_assignment=assignment)
    opts.out.mkdir(parents=True, exist_ok=False)
    np.savez(opts.out / "scores.npz", **artifact)
    receipt = dict(backbone=opts.model, mode=opts.mode, source_revision=ref,
                   weights_url=f"https://openaipublic.azureedge.net/clip/models/{expected}/{weight_file}",
                   weights_sha256=expected, weights_bytes=weight_path.stat().st_size,
                   shape=list(cos.shape), logit_scale=scale, dtype=str(cos.dtype),
                   cosine_range=[float(cos.min()), float(cos.max())],
                   logits_range=[float(logits.min()), float(logits.max())],
                   device=str(device), batch_size=opts.batch,
                   elapsed_seconds=time.perf_counter()-start, torch=torch.__version__,
                   torchvision=torchvision.__version__, numpy=np.__version__,
                   cuda_runtime=torch.version.cuda, python=sys.version.split()[0],
                   gpu=(torch.cuda.get_device_name(device) if device.type == "cuda" else None),
                   cuda_peak_allocated_bytes=(torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None),
                   scores_sha256=digest(opts.out / "scores.npz"), folds=folds)
    if folds:
        with np.load(opts.out / "scores.npz", allow_pickle=False) as saved:
            restored = np.empty_like(saved["scores"])
            for fold in folds:
                mask = saved["fold_assignment"] == fold["fold"]
                restored[mask] = 1 / (1 + np.exp(-(saved["cos"][mask] - fold["mu"]) / fold["sigma"]))
            error = float(np.max(np.abs(restored - saved["scores"])))
            if error != 0 or not np.array_equal(saved["ids"], np.array(ids)):
                raise ArithmeticError("saved calibration or image IDs cannot be reconstructed")
            receipt.update(fold_seed=FOLD_SEED, reconstruction_max_abs_error=error,
                           calibrated_range=[float(restored.min()), float(restored.max())])
        with (opts.out / "rows.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(("row", "ImageID", "fold"))
            writer.writerows((i, iid, int(fold)) for i, (iid, fold) in enumerate(zip(ids, assignment)))
    write_json(opts.out / "summary.json", receipt)
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", choices=tuple(WEIGHTS), required=True)
    parser.add_argument("--mode", choices=("single", "smoke", "full"), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--batch", type=int, default=16)
    score(parser.parse_args())
