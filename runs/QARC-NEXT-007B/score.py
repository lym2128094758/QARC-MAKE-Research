"""Independent per-node CLIP scoring of the fixed COCO image cohorts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from PIL import Image

from acquire import hash_file, output_json

RUN = Path(__file__).resolve().parent
P6 = RUN.parent/"QARC-NEXT-006"
sys.path.insert(0,str(P6))
# NEXT-006 fixed FP32 engine. Its entry-point validation stays separate.
from infer import load_engine, npz_atomic, validate_batch


def read(path):
    return json.loads(path.read_bytes())


def checked(path,digest):
    if hash_file(path)!=digest:
        raise ValueError(f"Changed preregistered artifact: {path}")
    return path


def locked_inputs():
    protocol=read(RUN/"protocol.json")
    graph=read(checked(RUN/"evidence/graph.json",protocol["graph_sha256"]))
    cohort=checked(RUN/"evidence/cohort.jsonl.gz",protocol["cohort_sha256"])
    with gzip.open(cohort,"rt",encoding="utf8") as f:
        rows=[json.loads(line) for line in f]
    if len({r["id"] for r in rows})!=len(rows) or len({r["sha256"] for r in rows})!=len(rows):
        raise ValueError("Duplicate ID or image hash crossed the freeze gate")
    if len({r["group"] for r in rows})!=len(rows) or any(r["source"]!="COCO 2017 val" for r in rows):
        raise ValueError("Unexpected source or near-duplicate group crossed the freeze gate")
    return protocol,graph,rows


def verify_commit(commit,protocol):
    for name,digest in {"protocol.json":hash_file(RUN/"protocol.json"),
                        "evidence/cohort.jsonl.gz":protocol["cohort_sha256"],
                        "evidence/graph.json":protocol["graph_sha256"]}.items():
        contents=subprocess.check_output(
            ["git","show",f"{commit}:runs/QARC-NEXT-007B/{name}"],cwd=RUN)
        if sha256(contents).hexdigest()!=digest:
            raise ValueError(f"Frozen commit does not bind live {name}")
    if subprocess.run(["git","merge-base","--is-ancestor",commit,"HEAD"],cwd=RUN).returncode:
        raise ValueError("Freeze commit is not in the current independent project history")


def fit_params(cos,ids,mids,model,score_sha,proto):
    values=cos.astype(np.float64).ravel()
    mean,std=float(values.mean()),float(values.std(ddof=0))
    mean2=math.fsum(map(float,values))/len(values)
    std2=math.sqrt(math.fsum((float(v)-mean2)**2 for v in values)/len(values))
    if not std>0 or max(abs(mean-mean2),abs(std-std2))>1e-12:
        raise ValueError("Failed independent standardization fit check")
    return dict(
        model=model,role="fit",inputs=dict(scores_sha256=score_sha,protocol_sha256=proto),
        input="pooled raw cosine by image and node, float64 canonical reductions, population ddof=0",
        n_images=len(ids),n_nodes=len(mids),n_cells=len(values),center=mean,scale=std,
        independent_max_moment_delta=max(abs(mean-mean2),abs(std-std2)),formula="sigmoid((cos-center)/scale)")


def main(args):
    import torch

    t0=time.perf_counter()
    protocol,graph,cohort=locked_inputs()
    protocol_sha=hash_file(RUN/"protocol.json")
    if args.role=="analysis":
        verify_commit(args.freeze_commit,protocol)
    role=[r for r in cohort if r["role"]==args.role]
    if len(role)!=protocol["counts"][args.role]:
        raise ValueError("Cohort cardinality differs from preregistration")
    batch=protocol["batch"]
    node_ids=[r["id"] for r in graph["nodes"]]
    prompts=[r["prompt_name"] for r in graph["nodes"]]
    source_proto=checked(P6/"protocol.json",protocol["next006_protocol_sha256"])
    recipe=dict(read(source_proto)["inference"],clip_fp32_recovery=True)
    destination=args.out/f"{args.model}-{args.role}"
    destination.mkdir(parents=True,exist_ok=True)
    metadata=destination/"summary.json"
    if metadata.exists():
        old=read(metadata)
        if any(old[k]!=v for k,v in dict(model=args.model,role=args.role,
                                         protocol_sha256=protocol_sha).items()):
            raise ValueError("Completed model receipt protocol differs")
        checked(destination/"scores.npz",old["scores_sha256"])
        print(f"{args.model} {args.role} reuse verified full scores",flush=True)
        return
    if args.role=="analysis":
        params=read(args.out/f"{args.model}-fit/parameters.json")
        receipt=read(args.out/f"{args.model}-fit/summary.json")
        checked(args.out/f"{args.model}-fit/scores.npz",receipt["scores_sha256"])
        if (params["inputs"]["protocol_sha256"]!=protocol_sha or params["model"]!=args.model or
                params["inputs"]["scores_sha256"]!=receipt["scores_sha256"] or
                receipt["smoke"] is None):
            raise ValueError("Fit lane did not pass its preregistered smoke and hash checks")
    if not torch.cuda.is_available():
        raise RuntimeError("Frozen CUDA engine unavailable")
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.cuda.reset_peak_memory_stats()
    pixel_root=(args.out/"media/jpg").resolve(strict=True)
    if pixel_root!=args.out.resolve()/"media"/"jpg":
        raise ValueError("COCO pixel root unexpectedly redirected")

    def image(r):
        started=time.perf_counter_ns()
        iid=r["id"]
        if len(iid)!=12 or not iid.isascii() or not iid.isdigit():
            raise ValueError("Unsafe image ID")
        path=pixel_root/f"{iid}.jpg"
        if path.resolve(strict=True)!=path:
            raise ValueError("Redirected COCO media")
        raw=path.read_bytes()
        if len(raw)!=r["photo_bytes"] or sha256(raw).hexdigest()!=r["sha256"]:
            raise ValueError(f"COCO bytes failed protocol: {iid}")
        with Image.open(BytesIO(raw)) as f:
            if f.format!="JPEG":
                raise ValueError(f"Expected official JPEG: {iid}")
            rgb=f.convert("RGB")
        return rgb,(time.perf_counter_ns()-started)/1e6

    results,receipts,runtimes=[],[],[]
    with torch.inference_mode(),ThreadPoolExecutor(max_workers=3) as pool:
        model_start=time.perf_counter()
        encode,_,scale,bias,engine=load_engine(args.assets,recipe,args.model,prompts,"cuda")
        model_seconds=time.perf_counter()-model_start
        for offset in range(0,len(role),batch):
            block=role[offset:offset+batch]
            ids=[r["id"] for r in block]
            path=destination/f"{offset:05d}.npz"
            info=path.with_suffix(".json")
            if info.exists():
                rec=read(info)
                if (rec["model"]!=args.model or rec["role"]!=args.role or rec["protocol_sha256"]!=protocol_sha
                        or rec["scale"]!=scale or rec["bias"]!=bias):
                    raise ValueError(f"Batch identity mismatch {path}")
                with np.load(checked(path,rec["sha256"]),allow_pickle=False) as data:
                    if data["ids"].tolist()!=ids or data["mids"].tolist()!=node_ids:
                        raise ValueError("Checkpoint axes differ")
                    cos,logits=data["cos"],data["logits"]
                validate_batch(cos,logits,scale,bias,(len(ids),len(node_ids)))
            else:
                tick=time.perf_counter_ns()
                decoded=list(pool.map(image,block))
                read_decode=(time.perf_counter_ns()-tick)/1e6
                images=[im for im,_ in decoded]
                tick=time.perf_counter_ns()
                cos=encode(images)
                encoded=(time.perf_counter_ns()-tick)/1e6
                logits=cos*scale+bias
                validate_batch(cos,logits,scale,bias,(len(ids),len(node_ids)))
                rec=dict(model=args.model,role=args.role,protocol_sha256=protocol_sha,
                         scale=scale,bias=bias,offset=offset,count=len(block),
                         timing=dict(read_decode_wall_ms=read_decode,preprocess_forward_wall_ms=encoded,
                                     read_decode_per_id_ms={iid:ms for iid,(_,ms) in zip(ids,decoded,strict=True)}))
                if offset==0 and args.role=="fit":
                    singles=np.concatenate([encode([im]) for im in images])
                    differences=dict(cosine=float(np.max(np.abs(cos-singles))),
                                     logits=float(np.max(np.abs(logits-(singles*scale+bias)))))
                    print(f"{args.model} 16 official fit images: {differences}",flush=True)
                    if differences["cosine"]>recipe["batch_absolute_tolerance"]["cos"] or (
                            differences["logits"]>recipe["batch_absolute_tolerance"]["logits"]):
                        raise ArithmeticError("Fixed precision gate did not pass")
                    rec["smoke"]=differences
                tick=time.perf_counter_ns()
                npz_atomic(path,ids=np.asarray(ids),mids=np.asarray(node_ids),cos=cos,logits=logits)
                rec["sha256"]=hash_file(path)
                rec["timing"]["checkpoint_write_ms"]=(time.perf_counter_ns()-tick)/1e6
                output_json(info,rec)
            results.append(cos)
            receipts.append(rec)
            if offset<112:
                runtimes.append(dict(offset=offset,count=len(block),**rec["timing"]))
            if (offset+batch)%512==0 or offset+batch>=len(role):
                print(args.model,args.role,min(offset+batch,len(role)),len(role),flush=True)
    merged=np.concatenate(results)
    ids=[r["id"] for r in role]
    complete=destination/"scores.npz"
    npz_atomic(complete,ids=np.asarray(ids),mids=np.asarray(node_ids),cos=merged,logits=merged*scale+bias)
    score_sha=hash_file(complete)
    if args.role=="fit":
        output_json(destination/"parameters.json",fit_params(merged,ids,node_ids,args.model,score_sha,protocol_sha))
    output_json(metadata,dict(
        model=args.model,role=args.role,scope="COCO-Stuff second visual data external verification",
        protocol_sha256=protocol_sha,freeze_commit=args.freeze_commit,model_source=engine,
        shape=list(merged.shape),dtype=str(merged.dtype),scores_sha256=score_sha,
        logit_scale=scale,logit_bias=bias,batch=batch,smoke=receipts[0].get("smoke"),
        checkpoint_sha256=[r["sha256"] for r in receipts],
        first_112_batch_timing=runtimes,seconds=time.perf_counter()-t0,model_load_and_text_encode_seconds=model_seconds,
        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),
        torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),
        precision="FP32, TF32 off, all parent and leaf scores independently obtained by text prompts"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--role",choices=("fit","analysis"),required=True)
    p.add_argument("--model",choices=("vit","rn50"),required=True)
    p.add_argument("--freeze-commit",required=True)
    main(p.parse_args())
