"""Re-encode verified images and run the locked clean/JPEG inference lanes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from PIL import Image, JpegImagePlugin, features, __version__ as pillow_version
import torch
from torchvision.transforms import CenterCrop, Compose, InterpolationMode, Normalize, Resize, ToTensor

from common import LOCK, P2, RUN, digest, dump, read_csv


def samples(smoke):
    manifest=RUN/"jpeg-sample.csv"
    supplement=RUN/"jpeg-thumbnail-supplement.csv"
    addon=json.loads((RUN/"jpeg-thumbnail-addendum.json").read_text(encoding="utf-8-sig"))
    if (digest(manifest)!=LOCK["jpeg"]["cohorts"]["sample_sha256"] or digest(supplement)!=addon["sha256"]):
        raise ValueError("changed JPEG sample manifest")
    cohort=read_csv(manifest)
    return [r for r in cohort if r["smoke"]=="1"] if smoke else sorted(cohort+read_csv(supplement),key=lambda r:r["ImageID"])


def run(data,out,smoke):
    start=time.perf_counter()
    if pillow_version!="13.0.0" or features.version_feature("libjpeg_turbo")!="3.2.0":
        raise RuntimeError("unexpected JPEG encoder version")
    out.mkdir(parents=True,exist_ok=False)
    rec=samples(smoke)
    qualities=[0,*LOCK["jpeg"]["qualities"]]
    for q in qualities[1:]:
        (out/str(q)).mkdir()

    def encode(row):
        iid=row["ImageID"]
        path=data/"images"/(iid+".jpg")
        raw=path.read_bytes()
        if sha256(raw).hexdigest()!=row["sha256"]:
            raise ValueError(f"raw source hash mismatch {iid}")
        results=[]
        with Image.open(BytesIO(raw)) as img:
            orientation=img.getexif().get(274)
            base=img.convert("RGB")
        pix=np.asarray(base,dtype=np.int16)
        raw_pix=sha256(base.tobytes()).hexdigest()
        for q in qualities[1:]:
            path=out/str(q)/(iid+".jpg")
            base.save(path,format="JPEG",quality=q,**LOCK["jpeg"]["args"])
            with Image.open(path) as jpeg:
                if jpeg.size!=base.size or JpegImagePlugin.get_sampling(jpeg)!=2 or jpeg.getexif():
                    raise ValueError(f"unexpected JPEG metadata {iid}/{q}")
                image=jpeg.convert("RGB")
            pixels=sha256(image.tobytes()).hexdigest()
            results.append(dict(id=iid,source=row["source"],q=q,width=base.width,height=base.height,
                                original_exif_orientation=orientation, original_bytes=len(raw),
                                raw_sha256=row["sha256"],raw_rgb_sha256=raw_pix,bytes=path.stat().st_size,
                                sha256=digest(path),rgb_sha256=pixels,changed=pixels!=raw_pix,
                                mean_abs_pixel=float(np.abs(np.asarray(image,dtype=np.int16)-pix).mean())))
        return results

    image_receipts=[]
    failures=[]
    with ThreadPoolExecutor(max_workers=8) as pool:
        jobs=[pool.submit(encode,r) for r in rec]
        for row,job in zip(rec,jobs):
            try:
                image_receipts.extend(job.result())
            except (OSError,ValueError) as e:
                failures.append(dict(id=row["ImageID"],error=str(e)))
    dump(out/"image-receipts.json",dict(rows=image_receipts,failures=failures))
    if failures or (smoke and not all(r["changed"] for r in image_receipts)):
        raise ValueError("JPEG smoke assets failed; see image receipts")
    print(f"JPEG {len(rec)} images x 3: changed {sum(r['changed'] for r in image_receipts)}/{len(image_receipts)} in {time.perf_counter()-start:.2f}s",flush=True)
    clip_root=data/"openai-clip"
    version=subprocess.check_output(["git","-C",str(clip_root),"rev-parse","HEAD"],text=True).strip()
    dirty=subprocess.check_output(["git","-C",str(clip_root),"status","--porcelain","--untracked-files=no"],text=True).strip()
    if version!="d05afc436d78f1c48dc0dbf8e5980a9d471f35f6" or dirty:
        raise ValueError("official CLIP checkout differs")
    sys.path.insert(0,str(clip_root))
    import clip
    anchors = json.loads((P2/"evidence/public-source.json").read_bytes())["weights"]
    ids=[r["ImageID"] for r in rec]
    pre=Compose([Resize(224,interpolation=InterpolationMode.BICUBIC),CenterCrop(224),ToTensor(),
                 Normalize((.48145466,.4578275,.40821073),(.26862954,.26130258,.27577711))])
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def read(q,iid):
        path=(out/str(q) if q else data/"images")/(iid+".jpg")
        with Image.open(path) as im:
            return pre(im.convert("RGB"))

    def unit(x):
        x=x.float()
        return x/x.norm(dim=-1,keepdim=True)

    for key,arch in (("vit","ViT-B/32"),("rn50","RN50")):
        inference_start=time.perf_counter()
        weight=data/"weights"/anchors[arch]["file"]
        if digest(weight)!=anchors[arch]["sha256"]:
            raise ValueError(f"changed {key} weights")
        source=data/f"predictions/{key}-full"
        if digest(source/"scores.npz")!=LOCK["input_sha256"][f"predictions/{key}-full/scores.npz"]:
            raise ValueError("changed clean NPZ")
        with np.load(source/"scores.npz",allow_pickle=False) as saved:
            mid=saved["mids"]
            order={i:j for j,i in enumerate(saved["ids"].tolist())}
            idx=[order[i] for i in ids]
            clean=saved["cos"][idx]
            clean_scores=saved["scores"][idx]
            fold=saved["fold_assignment"][idx]
            names=saved["names"]
        if device.type=="cuda":
            torch.cuda.reset_peak_memory_stats()
        model,_=clip.load(str(weight),device=device,jit=False)
        model.eval()
        folds=json.loads((source/"summary.json").read_bytes())["folds"]
        result={"ids":ids,"mids":mid,"fold":fold,"clean_scores":clean_scores}
        timing={}
        with torch.inference_mode(), ThreadPoolExecutor(max_workers=4) as pool:
            tokens=clip.tokenize(["a photo of a "+n.lower() for n in names])
            texts=torch.cat([unit(model.encode_text(t.to(device))).cpu() for t in tokens.split(128)])
            for q in qualities:
                qstart=time.perf_counter()
                outputs=[]
                for first in range(0,len(ids),16):
                    if time.perf_counter()-inference_start>LOCK["stop"]["gpu_seconds_per_stage"]:
                        raise TimeoutError(f"inference wall limit: {key}/{q}/{first}")
                    x=torch.stack(list(pool.map(lambda i:read(q,i),ids[first:first+16]))).to(device)
                    outputs.append(unit(model.encode_image(x)).cpu())
                cos=(torch.cat(outputs)@texts.T).numpy().astype(np.float32)
                scores=np.empty_like(cos)
                for param in folds:
                    mask=fold==param["fold"]
                    scores[mask]=1/(1+np.exp(-(cos[mask]-param["mu"])/param["sigma"]))
                result[f"cos{q}"]=cos
                result[f"scores{q}"]=scores
                result[f"logits{q}"]=cos*float(model.logit_scale.exp())
                timing[str(q)]=time.perf_counter()-qstart
        error=float(np.max(np.abs(result["cos0"]-clean)))
        q_clean=np.argsort(-clean,axis=1,kind="stable")[:,:4]
        q_replay=np.argsort(-result["cos0"],axis=1,kind="stable")[:,:4]
        report=dict(model=arch,rows=len(ids),encoder=pillow_version,libjpeg_turbo=features.version_feature("libjpeg_turbo"),
                    clean_cos_max_abs=error,clean_scores_max_abs=float(np.max(np.abs(result["scores0"]-clean_scores))),
                    clean_top4_set_differences=sum(set(a)!=set(b) for a,b in zip(q_clean,q_replay)),
                    device=str(device),weights_sha256=anchors[arch]["sha256"],code_sha256=digest(Path(__file__)),
                    inference_seconds=timing,elapsed_seconds=time.perf_counter()-inference_start,
                    peak_cuda_bytes=torch.cuda.max_memory_allocated() if device.type=="cuda" else None)
        dump(out/f"{key}-receipt.json",report)
        if error>.0005 or not all(np.isfinite(x).all() for x in (result[f"scores{q}"] for q in qualities)):
            raise ArithmeticError(f"clean replay or inference failed {arch}: {report}")
        np.savez(out/f"{key}.npz",**result)
        print(f"{key} clean/JPEG complete: {len(ids)} x 4; clean max Δ={error:.3g}; {time.perf_counter()-inference_start:.2f}s",flush=True)
        del model
        if device.type=="cuda":
            torch.cuda.empty_cache()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    run(a.data,a.out,a.smoke)
