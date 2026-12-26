"""Re-encode the 3,998 frozen COCO-Stuff val JPEGs once per quality, then score on CUDA."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from PIL import Image,JpegImagePlugin,features,__version__ as pillow
import torch

from protocol import P6,RUN,check,coco_manifest,digest,dump,gate,read,save_rows

sys.path.insert(0,str(P6))
from infer import load_engine,npz_atomic

BATCH=16


def run(args):
    start=time.perf_counter()
    lock,p=gate(args.assets)
    stamp=digest(RUN/"protocol.json")
    if sha256(subprocess.check_output(["git","show",
            f"{args.freeze}:runs/QARC-NEXT-008/protocol.json"],cwd=RUN)).hexdigest()!=stamp:
        raise ValueError("Missing immutable prerun protocol commit")
    check(args.out/"protocol.json",stamp)
    if pillow!=lock["m6"]["pillow"] or features.version_feature("libjpeg_turbo")!=lock["m6"]["libjpeg_turbo"]:
        raise ValueError("Unexpected JPEG encoder implementation")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    manifest=coco_manifest(p)
    graph=read(p["coco_graph"])
    mids=[r["id"] for r in graph["nodes"]]
    with np.load(p["coco_raw"],allow_pickle=False) as clean:
        ids=[r["id"] for r in manifest]
        if clean["ids"].tolist()!=ids or clean["mids"].tolist()!=mids:
            raise ValueError("COCO clean axes changed")
        clean_cos=clean["cos"]
    src=(args.assets/"QARC-NEXT-007B/media/jpg").resolve()
    target=args.out/"m6-score"
    target.mkdir(exist_ok=True)
    recipe=dict(read(p["clip_recipe"])["inference"],clip_fp32_recovery=True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_num_threads(3)
    torch.cuda.reset_peak_memory_stats()
    opts=lock["m6"]["options"]

    def decode(row,quality):
        iid=row["id"]
        try:
            path=src/f"{iid}.jpg"
            if len(iid)!=12 or not iid.isascii() or not iid.isdigit() or path.resolve(strict=True)!=path:
                raise ValueError("Invalid source path")
            raw=path.read_bytes()
            if len(raw)!=row["photo_bytes"] or sha256(raw).hexdigest()!=row["sha256"]:
                raise ValueError("Original COCO bytes changed")
            with Image.open(BytesIO(raw)) as photo:
                if photo.format!="JPEG":
                    raise ValueError("Wrong original format")
                exif=photo.getexif().get(274)
                rgb=photo.convert("RGB")
            if not quality:
                return rgb,None
            buf=BytesIO()
            rgb.save(buf,format="JPEG",quality=quality,**opts)
            encoded=buf.getvalue()
            with Image.open(BytesIO(encoded)) as jpeg:
                if jpeg.size!=rgb.size or JpegImagePlugin.get_sampling(jpeg)!=2 or jpeg.getexif():
                    raise ValueError("Unexpected JPEG output metadata")
                image=jpeg.convert("RGB")
            before,after=rgb.tobytes(),image.tobytes()
            return image,dict(id=iid,q=quality,source_sha256=row["sha256"],width=rgb.width,height=rgb.height,
                              original_exif_orientation=exif,pre_rgb_sha256=sha256(before).hexdigest(),
                              jpeg_sha256=sha256(encoded).hexdigest(),post_rgb_sha256=sha256(after).hexdigest(),
                              bytes=len(encoded),changed=before!=after,status="encoded")
        except (OSError,ValueError) as e:
            return None,dict(id=iid,q=quality,status="missing_or_encode_failure",error=str(e))

    def ranked(x):
        tie=np.argsort(np.argsort(mids))
        return np.lexsort((np.broadcast_to(tie,x.shape),-x),axis=1)[:,:4]

    receipt={}
    with torch.inference_mode(),ThreadPoolExecutor(max_workers=4) as pool:
        encode,_,scale,bias,engine=load_engine(args.assets,recipe,"vit",[n["prompt_name"] for n in graph["nodes"]],"cuda")
        chunk=list(pool.map(lambda r:decode(r,0),manifest[:BATCH]))
        failed=[r for im,r in chunk if im is None]
        if failed:
            dump(target/"smoke-failures.json",failed)
            raise ValueError("Frozen clean smoke images missing")
        check_cos=encode([im for im,_ in chunk])
        error=float(np.abs(check_cos-clean_cos[:BATCH]).max())
        equal_rank=np.array_equal(ranked(check_cos),ranked(clean_cos[:BATCH]))
        dump(target/"clean-smoke.json",dict(ids=ids[:BATCH],n=BATCH,cosine_max_abs_delta=error,
                                           same_ordered_top4=bool(equal_rank),prior_sha256=digest(p["coco_raw"]),
                                           protocol_sha256=stamp))
        if not np.isfinite(check_cos).all() or error>1e-4 or not equal_rank:
            raise ArithmeticError("Clean replay drift")
        print("Clean smoke",error,"same ordered top-4",equal_rank,flush=True)
        for quality in lock["m6"]["qualities"]:
            tick=time.perf_counter()
            qdir=target/f"q{quality}"
            qdir.mkdir(exist_ok=True)
            end=qdir/"scores.npz"
            note=qdir/"receipt.json"
            media=qdir/"media.jsonl.gz"
            if note.exists():
                item=read(note)
                check(end,item["scores_sha256"])
                check(media,item["media_sha256"])
                if item["protocol_sha256"]!=stamp:
                    raise ValueError("Stale quality receipt")
                receipt[str(quality)]=item
                continue
            chunks,records,shards=[],[],[]
            for offset in range(0,len(manifest),BATCH):
                batch=manifest[offset:offset+BATCH]
                chunk_ids=ids[offset:offset+BATCH]
                batch_path=qdir/f"{offset:05d}.npz"
                meta=batch_path.with_suffix(".json")
                if meta.exists():
                    item=read(meta)
                    if (item["protocol_sha256"],item["q"],item["ids"])!=(stamp,quality,chunk_ids):
                        raise ValueError("Resume shard identity mismatch")
                    with np.load(check(batch_path,item["sha256"]),allow_pickle=False) as data:
                        cosine=data["cos"]
                else:
                    chunk=list(pool.map(lambda r:decode(r,quality),batch))
                    ix=[i for i,(im,_) in enumerate(chunk) if im is not None]
                    cosine=np.full((len(batch),len(mids)),np.nan,dtype=np.float32)
                    if ix:
                        scored=encode([chunk[i][0] for i in ix])
                        if not np.isfinite(scored).all() or np.abs(scored).max()>1.00001:
                            raise ArithmeticError("Nonfinite JPEG model scores")
                        cosine[ix]=scored
                    npz_atomic(batch_path,ids=np.asarray(chunk_ids),mids=np.asarray(mids),cos=cosine)
                    item=dict(protocol_sha256=stamp,q=quality,ids=chunk_ids,sha256=digest(batch_path),
                              media=[r for _,r in chunk])
                    dump(meta,item)
                chunks.append(cosine)
                shards.append(item["sha256"])
                records.extend(item["media"])
                if (offset+BATCH)%512==0 or offset+BATCH>=len(ids):
                    print(f"JPEG Q{quality}: {min(offset+BATCH,len(ids))}/{len(ids)}",flush=True)
            all_cos=np.concatenate(chunks)
            npz_atomic(end,ids=np.asarray(ids),mids=np.asarray(mids),cos=all_cos,logits=all_cos*scale+bias)
            save_rows(media,records)
            item=dict(q=quality,protocol_sha256=stamp,scores_sha256=digest(end),media_sha256=digest(media),
                      shape=list(all_cos.shape),shards=shards,failed=sum(r["status"]!="encoded" for r in records),
                      unchanged=sum(r.get("changed") is False for r in records),wall_seconds=time.perf_counter()-tick)
            dump(note,item)
            receipt[str(quality)]=item
    dump(target/"summary.json",dict(protocol_sha256=stamp,pillow=pillow,
                                   libjpeg_turbo=features.version_feature("libjpeg_turbo"),options=opts,
                                   torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),
                                   engine=engine,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                   peak_reserved_bytes=torch.cuda.max_memory_reserved(),seconds=time.perf_counter()-start,
                                   conditions=receipt))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--freeze",required=True)
    run(p.parse_args())
