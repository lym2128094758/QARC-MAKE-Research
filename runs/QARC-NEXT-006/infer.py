"""Resume exact-axis GPU scoring on the frozen validation-fit cohort only."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
from io import BytesIO
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from PIL import Image

from guard import (MODELS, P2, P3, RUN, allowed_path, checked, digest, dump, fit_labels,
                   identity_hash, manifests, read, source_files)


def npz_atomic(path, **arrays):
    temp = path.with_suffix(".part")
    with temp.open("wb") as stream:
        np.savez(stream, **arrays)
    temp.replace(path)


def prepare(assets, config, out):
    fit, cohorts = manifests(assets, config)
    paths = source_files(assets)
    with checked(paths["axis"], config["input_sha256"]["axis"]).open(
            encoding="utf-8-sig", newline="") as stream:
        mids, names = zip(*csv.reader(stream), strict=True)
    if list(mids) != checked(paths["mid_order"], config["input_sha256"]["mid_order"]).read_text(
            encoding="utf8").splitlines():
        raise ValueError("Unaligned class-description MID axis")
    y = fit_labels(assets, config, fit, mids)
    ids = np.asarray([r["id"] for r in fit])
    if (out / "labels.npz").exists():
        with np.load(out / "labels.npz", allow_pickle=False) as old:
            if not all(np.array_equal(old[k], v) for k, v in dict(ids=ids, mids=mids, labels=y).items()):
                raise ValueError("Stale fitting label archive")
    else:
        npz_atomic(out / "labels.npz", ids=ids, mids=mids, labels=y)
    dump(out / "input-audit.json", {
        "identity": {k: {"n": len(v), "canonical_id_sha256": identity_hash(v)} for k, v in cohorts.items()},
        "pairwise_id_and_sha256_intersection": 0, "official_test_access": "published ID and SHA-256 only",
        "fit_ids_sha256": hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest(),
        "validation_labels_sha256": digest(out / "labels.npz"),
        "known_positive": int((y == 1).sum()), "known_negative": int((y == 0).sum()),
        "unknown": int((y == -1).sum()), "shape": list(y.shape)})
    return fit, cohorts, mids, names


def load_engine(assets, recipe, model_id, names, device):
    import torch

    if model_id == "siglip":
        sys.path.insert(0, str(assets / "QARC-NEXT-003/packages"))
        from transformers import AutoModel, AutoProcessor, __version__
        model_dir = assets / "QARC-NEXT-003/siglip-model"
        for name, stamp in recipe["siglip_files"].items():
            checked(model_dir / name, stamp["sha256"])
        processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
        model = AutoModel.from_pretrained(model_dir, local_files_only=True, use_safetensors=True,
                                          attn_implementation="sdpa").to(device).eval()
        prompts = [recipe["siglip_prompt"].format(**{"lowercase class name": name.lower()}) for name in names]
        tokens = processor(text=prompts, padding="max_length", truncation=True, return_tensors="pt")

        def token_slice(left, right):
            return {k: v[left:right].to(device) for k, v in tokens.items()}

        def unit(x):
            return torch.nn.functional.normalize(x.float(), dim=-1)

        text = torch.cat([unit(model.get_text_features(**token_slice(i, i+32)))
                          for i in range(0, len(names), 32)])
        scale, bias = float(model.logit_scale.exp().item()), float(model.logit_bias.item())

        def encode(images):
            pixels = processor(images=images, return_tensors="pt")["pixel_values"].to(device)
            return (unit(model.get_image_features(pixel_values=pixels)) @ text.T).cpu().numpy()

        def official(images, cos):
            pixels = processor(images=images[:2], return_tensors="pt")["pixel_values"].to(device)
            raw = model(pixel_values=pixels, **token_slice(0, 8)).logits_per_image.cpu().numpy()
            return float(np.max(np.abs(raw - (cos[:2, :8] * scale + bias))))

        return encode, official, scale, bias, {"transformers": __version__, "revision": recipe["siglip_revision"],
                                              "weights_sha256": recipe["siglip_files"]["model.safetensors"]["sha256"]}

    data = assets / "public-rebuild-v1"
    clip_dir = data / "openai-clip"
    rev = subprocess.check_output(["git", "-C", str(clip_dir), "rev-parse", "HEAD"], text=True).strip()
    if rev != recipe["clip_source"] or subprocess.check_output(
        ["git", "-C", str(clip_dir), "status", "--porcelain", "--untracked-files=no"], text=True
    ).strip():
        raise ValueError("Changed official CLIP checkout")
    sys.path.insert(0, str(clip_dir))
    sys.path.insert(0, str(P2))
    import clip
    from score import NORMALIZE_MEAN, NORMALIZE_STD
    from torchvision.transforms import CenterCrop, Compose, InterpolationMode, Normalize, Resize, ToTensor

    spec = recipe["clip_weights"][{"vit": "ViT-B/32", "rn50": "RN50"}[model_id]]
    weight = checked(data / "weights" / spec["file"], spec["sha256"])
    model, _ = clip.load(str(weight), device=device, jit=False)
    if recipe.get("clip_fp32_recovery"):
        model.float()
    model.eval()
    preprocess = Compose([Resize(224, interpolation=InterpolationMode.BICUBIC), CenterCrop(224),
                          ToTensor(), Normalize(NORMALIZE_MEAN, NORMALIZE_STD)])
    tokens = clip.tokenize([recipe["clip_prompt"].format(**{"lowercase class name": n.lower()}) for n in names])

    def unit(tensor):
        tensor = tensor.float()
        return tensor / tensor.norm(dim=-1, keepdim=True)

    text = torch.cat([unit(model.encode_text(t.to(device))).cpu() for t in tokens.split(128)])
    scale = float(model.logit_scale.exp().float().cpu())

    def encode(images):
        batch = torch.stack([preprocess(im) for im in images]).to(device)
        return (unit(model.encode_image(batch)).cpu() @ text.T).numpy()

    return encode, None, scale, 0.0, {"revision": rev, "weights_sha256": spec["sha256"]}


def validate_batch(cos, logits, scale, bias, shape):
    if (cos.shape != shape or logits.shape != shape or cos.dtype != np.float32 or
            logits.dtype != np.float32 or not np.isfinite(cos).all() or
            np.max(np.abs(cos)) > 1.00001 or not np.isfinite(logits).all() or
            not np.array_equal(cos * scale + bias, logits)):
        raise ArithmeticError("Invalid batch scores, dtype, bounds or logit factorization")


def score(args):
    import torch

    start = time.perf_counter()
    cfg = read(RUN / "protocol.json")
    config_hash = digest(RUN / "protocol.json")
    execution_version = config_hash
    if args.model != "siglip" and args.precision_recovery:
        addendum = RUN / "precision-addendum.json"
        rule = read(addendum)
        compatibility = read(RUN / "execution-compat.json")
        pinned = compatibility["from_inference_sha256"] == rule["inference_sha256"] and (
            compatibility["to_inference_sha256"] == digest(Path(__file__)))
        if rule["protocol_sha256"] != config_hash or not pinned:
            raise ValueError("Invalid precision recovery addendum")
        execution_version = digest(addendum)
        cfg["inference"]["clip_fp32_recovery"] = True
    checked(args.out / "protocol.json", config_hash)
    args.out.mkdir(parents=True, exist_ok=True)
    fit, cohorts, mids, names = prepare(args.assets, cfg, args.out)
    recipe = cfg["inference"]
    if not torch.cuda.is_available():
        raise RuntimeError("Pinned CUDA environment unavailable")
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = "cuda"
    path = args.out / f"{args.model}-{args.mode}"
    path.mkdir(exist_ok=True)
    if args.mode == "full":
        smoke = args.out / f"{args.model}-smoke"
        proof = read(smoke / "summary.json")
        checked(smoke / "scores.npz", proof["scores_sha256"])
        if proof.get("execution_version", proof["protocol_sha256"]) != execution_version or proof["shape"] != [16, 601]:
            raise ValueError("Full inference requires passing same-protocol smoke")
    else:
        fit = fit[:recipe["smoke_first_sorted_ids"]]
    ids = [r["id"] for r in fit]
    root = args.assets / "QARC-NEXT-005/holdout-full/validation"
    forbidden = set(cohorts["old_exploration"]) | set(cohorts["official_test"])
    allowed = cohorts["validation_fit"]

    def image(row):
        iid, sha = row["id"], row["sha256"]
        location = allowed_path(root, iid, sha, allowed, forbidden)
        raw = location.read_bytes()
        if len(raw) != int(row["bytes"]) or hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError(f"Wrong fitting JPEG bytes: {iid}")
        with Image.open(BytesIO(raw)) as opened:
            if opened.format != "JPEG":
                raise ValueError(f"Wrong fitting media format: {iid}")
            return opened.convert("RGB")

    if (path / "summary.json").is_file():
        summary = read(path / "summary.json")
        checked(path / "scores.npz", summary["scores_sha256"])
        if summary.get("execution_version", summary["protocol_sha256"]) != execution_version or summary["shape"] != [len(ids), 601]:
            raise ValueError("Existing output belongs to a different protocol or split")
        print("Reused complete verified artifact", path, flush=True)
        return
    torch.cuda.reset_peak_memory_stats()
    matrices, batches, first_check = [], [], None

    with torch.inference_mode(), ThreadPoolExecutor(max_workers=recipe["decode_workers"]) as workers:
        encode, official, scale, bias, engine = load_engine(args.assets, recipe, args.model, names, device)
        for lo in range(0, len(ids), recipe["batch"]):
            hi = min(lo + recipe["batch"], len(ids))
            shard = path / f"batch-{lo:04d}.npz"
            receipt = shard.with_suffix(".json")
            if receipt.exists():
                stamp = read(receipt)
                checked(shard, stamp["sha256"])
                if (stamp.get("execution_version", stamp["protocol_sha256"]) != execution_version or stamp["model"] != args.model or
                        stamp["start"] != lo or stamp["stop"] != hi or
                        stamp["scale"] != scale or stamp["bias"] != bias):
                    raise ValueError(f"Wrong resumed checkpoint: {shard}")
                with np.load(shard, allow_pickle=False) as saved:
                    if list(saved["ids"]) != ids[lo:hi] or list(saved["mids"]) != list(mids):
                        raise ValueError(f"Wrong checkpoint axes: {shard}")
                    cos, raw = saved["cos"], saved["logits"]
                validate_batch(cos, raw, scale, bias, (hi-lo, len(mids)))
            else:
                images = list(workers.map(image, fit[lo:hi]))
                cos = encode(images)
                raw = cos * scale + bias
                validate_batch(cos, raw, scale, bias, (hi-lo, len(mids)))
                stamp = dict(model=args.model, start=lo, stop=hi, protocol_sha256=config_hash, execution_version=execution_version,
                             scale=scale, bias=bias)
                if lo == 0 and args.mode == "smoke":
                    single = np.concatenate([encode([im]) for im in images])
                    diff = float(np.max(np.abs(single - cos)))
                    delta = float(np.max(np.abs(single * scale + bias - raw)))
                    forward = None if official is None else official(images, cos)
                    limits = recipe["batch_absolute_tolerance"]
                    print(f"Batch check {args.model}: cos={diff:g}, logits={delta:g}, forward={forward}", flush=True)
                    if diff > limits["cos"] or delta > limits["logits"] or (
                        forward is not None and forward > recipe["siglip_forward_absolute_tolerance"]
                    ):
                        raise ArithmeticError(f"Batch/forward instability: {diff} / {delta} / {forward}")
                    stamp["first_check"] = dict(cos_max_abs=diff, logits_max_abs=delta, forward_max_abs=forward)
                npz_atomic(shard, ids=np.array(ids[lo:hi]), mids=np.array(mids), cos=cos, logits=raw)
                stamp["sha256"] = digest(shard)
                dump(receipt, stamp)
            if lo == 0:
                first_check = stamp.get("first_check")
            matrices.append(cos)
            batches.append(stamp["sha256"])
            if hi == len(ids) or hi % 128 == 0:
                print(args.model, args.mode, hi, "/", len(ids), flush=True)
    cos = np.concatenate(matrices)
    raw = cos * scale + bias
    if args.mode == "smoke" and first_check is None:
        raise ValueError("Missing smoke batch equivalence receipt")
    if args.mode == "full":
        with np.load(smoke / "scores.npz", allow_pickle=False) as previous:
            if list(previous["ids"]) != ids[:16] or not np.array_equal(cos[:16], previous["cos"]):
                raise ValueError("Full first batch differs from frozen smoke")
    output = path / "scores.npz"
    npz_atomic(output, ids=np.array(ids), mids=np.array(mids), names=np.array(names), cos=cos, logits=raw)
    dump(path / "summary.json", {
        "model": args.model, "mode": args.mode, "shape": list(cos.shape), "dtype": str(cos.dtype),
        "protocol_sha256": config_hash, "execution_version": execution_version, "engine": engine, "scale": scale, "bias": bias,
        "score_ranges": {"cos": [float(cos.min()), float(cos.max())], "logits": [float(raw.min()), float(raw.max())]},
        "batch_sha256": batches, "batch_equivalence": first_check, "scores_sha256": digest(output),
        "elapsed_seconds": time.perf_counter()-start, "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(), "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda, "gpu": torch.cuda.get_device_name(), "python": sys.version.split()[0],
        "numpy": np.__version__,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--mode", choices=("smoke", "full"), required=True)
    parser.add_argument("--precision-recovery", action="store_true")
    score(parser.parse_args())
