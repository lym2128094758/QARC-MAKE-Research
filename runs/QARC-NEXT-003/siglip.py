"""Score the locked NEXT-002 bytes with the pinned official SigLIP checkpoint."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch
from transformers import AutoModel, AutoProcessor, __version__ as transformers_version

from diagnose import RUN, PROTOCOL, digest, dump

sys.path.insert(0, str(RUN.parent / "QARC-NEXT-002"))
from score import calibrate

WEIGHT_SHA = "2c63cb7d1f2e95ba501893cbb8faeb4ea9a3af295498d35097126228659c2af8"


def run(args):
    t0 = time.perf_counter()
    known = PROTOCOL["siglip"]
    model_file = args.model / "model.safetensors"
    if digest(model_file) != WEIGHT_SHA:
        raise ValueError("SigLIP weight does not match publisher SHA-256")
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model = AutoModel.from_pretrained(args.model, local_files_only=True,
                                    use_safetensors=True, attn_implementation="sdpa").to(device).eval()
    with np.load(args.data / "predictions/vit-full/scores.npz", allow_pickle=False) as original:
        ids, mids, names = original["ids"], original["mids"], original["names"]
        expected_folds = original["fold_assignment"]
    if args.mode == "smoke":
        ids = ids[:16]
    with (RUN.parent / "QARC-NEXT-002/evidence/images.csv").open(encoding="utf8", newline="") as stream:
        image_hashes = {r["ImageID"]: r["sha256"] for r in csv.DictReader(stream)}
    prompts = [known["prompt"].format(**{"lowercase class name": name.lower()}) for name in names]

    def read_image(iid):
        raw = (args.data / "images" / f"{iid}.jpg").read_bytes()
        if sha256(raw).hexdigest() != image_hashes[iid]:
            raise ValueError(f"wrong bytes for {iid}")
        with Image.open(BytesIO(raw)) as image:
            return image.convert("RGB")

    def normalize(features):
        return torch.nn.functional.normalize(features.float(), dim=-1)

    cosines, first_check = [], None
    with torch.inference_mode(), ThreadPoolExecutor(max_workers=4) as workers:
        tokens = processor(text=prompts, padding="max_length", truncation=True, return_tensors="pt")
        text = torch.cat([normalize(model.get_text_features(**{
            key: val[i:i+32].to(device) for key, val in tokens.items()})) for i in range(0, len(names), 32)])
        scale = float(model.logit_scale.exp().item())
        bias = float(model.logit_bias.item())
        for offset in range(0, len(ids), args.batch):
            images = list(workers.map(read_image, ids[offset:offset+args.batch]))
            pixels = processor(images=images, return_tensors="pt")["pixel_values"].to(device)
            cos = normalize(model.get_image_features(pixel_values=pixels)) @ text.T
            matrices = cos.cpu().numpy()
            cosines.append(matrices)
            if first_check is None:
                full = model(pixel_values=pixels[:2], **{k: v[:8].to(device) for k, v in tokens.items()})
                first_check = float(np.max(np.abs(full.logits_per_image.cpu().numpy() -
                                                   (matrices[:2, :8] * scale + bias))))
                if first_check > 1e-4:
                    raise ArithmeticError(f"factorized SigLIP logits differ from official forward {first_check}")
            if offset % (args.batch * 20) == 0 or offset + args.batch >= len(ids):
                print(f"SigLIP {args.mode}: {min(offset + args.batch, len(ids))}/{len(ids)}", flush=True)
    cos = np.concatenate(cosines).astype(np.float32)
    logits = cos * scale + bias
    official_sigmoid = (1 / (1 + np.exp(-logits))).astype(np.float32)
    scores, fold_ids, folds = calibrate(cos)
    if args.mode == "full" and not np.array_equal(fold_ids, expected_folds):
        raise ArithmeticError("SigLIP fold assignment differs from locked CLIP folds")
    args.out.mkdir(parents=True, exist_ok=False)
    output = args.out / "scores.npz"
    np.savez(output, ids=ids, mids=mids, names=names, cos=cos, logits=logits, scores=scores,
             native_sigmoid=official_sigmoid, fold_assignment=fold_ids)
    with np.load(output, allow_pickle=False) as saved:
        reconstructed = np.empty_like(saved["scores"])
        for fold in folds:
            test = saved["fold_assignment"] == fold["fold"]
            reconstructed[test] = 1 / (1 + np.exp(-(saved["cos"][test] - fold["mu"]) / fold["sigma"]))
        error = float(np.max(np.abs(reconstructed - saved["scores"])))
    if error != 0 or not np.isfinite(logits).all():
        raise ArithmeticError("SigLIP scores did not reconstruct")
    with (args.out / "rows.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("row", "ImageID", "fold"))
        writer.writerows((i, iid, int(fold)) for i, (iid, fold) in enumerate(zip(ids, fold_ids)))
    dump(args.out / "summary.json", dict(
        mode=args.mode, model=known["id"], revision=known["revision"], weights_sha256=WEIGHT_SHA,
        model_files={f.name: dict(sha256=digest(f), bytes=f.stat().st_size) for f in args.model.iterdir() if f.is_file()},
        prompt=known["prompt"], device=str(device), torch=torch.__version__, transformers=transformers_version,
        batch_size=args.batch, shape=list(scores.shape), logit_scale_exp=scale, logit_bias=bias,
        cosine_range=[float(cos.min()), float(cos.max())], logit_range=[float(logits.min()), float(logits.max())],
        fold_seed=known["calibration_seed"], folds=folds, max_reconstruction_error=error,
        official_forward_max_abs_delta=first_check, elapsed_seconds=time.perf_counter()-t0,
        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        npz_bytes=output.stat().st_size, npz_sha256=digest(output)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("smoke", "full"), required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--batch", type=int, default=16)
    run(parser.parse_args())
