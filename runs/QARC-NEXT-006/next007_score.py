"""Future approved-only ViT evaluation inference. No official pixels opened during preflight."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
from io import BytesIO
from pathlib import Path
import time

from confirmation_gate import check_config
from guard import RUN, checked, digest, dump, manifests, read, source_files


def main(args):
    config, gate = check_config(args.config, execute=args.execute)
    if not gate["official_execution_enabled"]:
        print(gate, flush=True)
        return
    if args.assets is None or args.out is None:
        raise ValueError("An approved execution needs an asset root and local destination")
    import numpy as np
    from PIL import Image
    import torch
    from infer import load_engine, npz_atomic, validate_batch

    start = time.perf_counter()
    protocol = read(RUN / "protocol.json")
    _, membership = manifests(args.assets, protocol)
    official = membership["official_test"]
    ids = sorted(official)
    pixels = (args.assets / "QARC-NEXT-005/holdout-full/test").resolve(strict=True)
    if pixels.name != "test" or pixels.parent.name != "holdout-full":
        raise ValueError("Official test pixel root is not the frozen split")
    destination = args.out.resolve()
    if (args.assets.resolve() not in destination.parents or destination == pixels or
            pixels in destination.parents or
            any(part.casefold() in {"public-rebuild-v1","qarc-next-005","qarc-next-006"}
                for part in destination.relative_to(args.assets.resolve()).parts)):
        raise ValueError("Use a new NEXT-007 local asset directory")
    with checked(source_files(args.assets)["axis"], protocol["input_sha256"]["axis"]).open(
            encoding="utf-8-sig", newline="") as stream:
        mids, names = zip(*csv.reader(stream), strict=True)
    reference_mids = checked(source_files(args.assets)["mid_order"],
                             protocol["input_sha256"]["mid_order"]).read_text(encoding="utf8").splitlines()
    if list(mids) != reference_mids:
        raise ValueError("Class-description MID axis differs from frozen solver axis")
    recipe = protocol["inference"] | {"clip_fp32_recovery": True}
    if not torch.cuda.is_available():
        raise RuntimeError("Signed ViT FP32 CUDA score path is unavailable")
    torch.set_num_threads(recipe["decode_workers"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()

    def image(iid):
        path = pixels / f"{iid}.jpg"
        if iid not in official or path.resolve(strict=True) != path or not path.is_file():
            raise ValueError(f"Unrecognized or redirected official input: {iid}")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != official[iid]:
            raise ValueError(f"Official test bytes differ for {iid}")
        with Image.open(BytesIO(raw)) as decoded:
            if decoded.format != "JPEG":
                raise ValueError(f"Official test image is not JPEG: {iid}")
            return decoded.convert("RGB")

    binding = {
        "approved_configuration_sha256":gate["configuration_sha256"],
        "identity_sha256":protocol["test_identity_only_sha256"],
        "implementation_sha256":digest(Path(__file__)),
        "inference_sha256":digest(RUN/"infer.py"),
    }
    destination.mkdir(parents=True,exist_ok=True)
    state = destination/"binding.json"
    if state.exists() and read(state) != binding:
        raise ValueError("Checkpoint belongs to a different approval, manifest or implementation")
    if not state.exists():
        dump(state,binding)
    matrix, first_check, batch_hashes = [], None, []
    with torch.inference_mode(), ThreadPoolExecutor(max_workers=recipe["decode_workers"]) as pool:
        encode, _, scale, bias, engine = load_engine(args.assets,recipe,"vit",names,"cuda")
        for lo in range(0,len(ids),recipe["batch"]):
            stripe = ids[lo:lo+recipe["batch"]]
            file = destination/f"batch-{lo:04}.npz"
            info = file.with_suffix(".json")
            if info.exists():
                r = read(info)
                if r["binding"] != binding:
                    raise ValueError(f"Unverified prior shard: {file.name}")
                with np.load(checked(file,r["sha256"]),allow_pickle=False) as shard:
                    if shard["ids"].tolist() != stripe or shard["mids"].tolist() != list(mids):
                        raise ValueError(f"Wrong resumed shard axis: {file.name}")
                    cos, logits = shard["cos"],shard["logits"]
                validate_batch(cos,logits,scale,bias,(len(stripe),len(mids)))
            else:
                images = list(pool.map(image,stripe))
                cos = encode(images)
                logits = cos*scale+bias
                validate_batch(cos,logits,scale,bias,(len(stripe),len(mids)))
                r = {"binding":binding}
                if lo == 0:
                    single = np.concatenate([encode([im]) for im in images])
                    observed = float(np.max(np.abs(single-cos)))
                    observed_raw = float(np.max(np.abs(single*scale+bias-logits)))
                    limits = recipe["batch_absolute_tolerance"]
                    if observed > limits["cos"] or observed_raw > limits["logits"]:
                        raise ArithmeticError("Official ViT smoke stability check failed")
                    r["batch_check"] = {"cos_max_abs":observed,"logits_max_abs":observed_raw}
                npz_atomic(file,ids=np.array(stripe),mids=np.array(mids),cos=cos,logits=logits)
                r["sha256"] = digest(file)
                dump(info,r)
            if lo == 0:
                first_check = r.get("batch_check")
                if first_check is None:
                    raise ValueError("No batch-versus-singleton smoke receipt")
            matrix.append(cos)
            batch_hashes.append(r["sha256"])
    cosine = np.concatenate(matrix)
    score = destination/"scores.npz"
    npz_atomic(score,ids=np.array(ids),mids=np.array(mids),cos=cosine,logits=cosine*scale+bias)
    dump(destination/"score-receipt.json",dict(
        binding, status="verified", split="official_test", role="evaluation_only",
        engine="clip-vit-b32-fp32-tf32-off", weights_sha256=engine["weights_sha256"],
        checkpoint_revision=engine["revision"], logit_scale=scale, logit_bias=bias,
        batch_check_pass=True,batch_check=first_check,batch_sha256=batch_hashes,
        scores_sha256=digest(score), shape=list(cosine.shape),
        cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        wall_seconds=time.perf_counter()-start,refit_performed=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=RUN/"confirmation-candidate.json")
    parser.add_argument("--execute",action="store_true")
    parser.add_argument("--assets",type=Path)
    parser.add_argument("--out",type=Path)
    main(parser.parse_args())
