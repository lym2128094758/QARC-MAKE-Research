"""Public external-domain and supervised model readiness checks, without experiment statistics."""
import argparse
from collections import Counter, defaultdict, deque
import csv
from concurrent.futures import ThreadPoolExecutor
from hashlib import md5
from io import BytesIO
import json
from math import gcd
from pathlib import Path
import re
import struct
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import wave
import zipfile
import zlib

import numpy as np
from scipy.signal import resample_poly

from common import P2,RUN,digest,dump

ZENODO="https://zenodo.org/records/4060432/files/"
MAX_RANGE=8*1024**2
MODEL="MIT/ast-finetuned-audioset-10-10-0.4593"
REV="f826b80d28226b62986cc218e5cec390b1096902"


def topology(nodes,edges):
    parents=Counter(c for _,c in edges)
    children=defaultdict(list)
    adj=defaultdict(list)
    for p,c in edges:
        children[p].append(c)
        adj[p].append(c)
        adj[c].append(p)
    roots={i for i in nodes if not parents[i]}
    seen=set(roots)
    queue=deque(roots)
    while queue:
        p=queue.popleft()
        for c in children[p]:
            parents[c]-=1
            if parents[c]==0:
                queue.append(c)
                seen.add(c)
    unreached=set(nodes)
    sizes=[]
    while unreached:
        queue=[unreached.pop()]
        for p in queue:
            for c in adj[p]:
                if c in unreached:
                    unreached.remove(c)
                    queue.append(c)
        sizes.append(len(queue))
    counts=Counter(c for _,c in edges)
    return dict(nodes=len(nodes),edges=len(edges),is_DAG=len(seen)==len(nodes),roots=len(roots),
                multiparent=sum(v>1 for v in counts.values()),weak_components=len(sizes),
                isolated=sizes.count(1),largest_component=max(sizes,default=0),direction="parent to child")


def fetch_slice(filename,start,size,limit):
    if not 0<size<=MAX_RANGE or start<0 or start+size>limit:
        raise ValueError("invalid or oversized external ZIP range")
    end=start+size-1
    base=ZENODO+filename
    for attempt in range(2):
        try:
            url=f"{base}?download=1&qarc_range={start}-{end}"
            req=Request(url,headers={"Range":f"bytes={start}-{end}","User-Agent":"QARC research asset preflight/1.0"})
            with urlopen(req,timeout=25) as res:
                expected=f"bytes {start}-{end}/{limit}"
                if res.status!=206 or res.headers.get("Content-Range")!=expected:
                    raise OSError(f"byte-range gate got {res.status}, {res.headers.get('Content-Range')}")
                raw=res.read(size+1)
            if len(raw)!=size:
                raise OSError("incomplete ranged bytes")
            return raw,dict(url=base,start=start,end=end,status=206,bytes=len(raw))
        except (OSError,URLError) as err:
            if attempt==1:
                raise OSError(f"{base} bytes={start}-{end}: {err}") from err
    raise RuntimeError("unreachable")


def addresses(sizes):
    tail,req=fetch_slice("FSD50K.eval_audio.zip",sizes[1]-65557,65557,sizes[1])
    pos=tail.rfind(b"PK\x05\x06")
    if pos<0:
        raise ValueError("missing ZIP central directory locator")
    sig,disk,cd_disk,n0,n,size,start,comment=struct.unpack_from("<4s4H2IH",tail,pos)
    if (disk,cd_disk)!=(1,1) or n0!=n or n<10000 or pos+22+comment!=len(tail):
        raise ValueError("unexpected split ZIP directory layout")
    central,req2=fetch_slice("FSD50K.eval_audio.zip",start,size,sizes[1])
    seen={}
    at=0
    for _ in range(n):
        fields=struct.unpack_from("<4s6H3I5H2I",central,at)
        if fields[0]!=b"PK\x01\x02":
            raise ValueError("invalid central directory")
        nl,xl,cl=fields[10:13]
        name=central[at+46:at+46+nl].decode("utf8")
        seen[name.rsplit("/",1)[-1]]=fields
        at+=46+nl+xl+cl
    return seen,[req,req2]


def read_clip(fields,sizes):
    current,start=fields[13],fields[16]
    requests=[]
    filenames=("FSD50K.eval_audio.z01","FSD50K.eval_audio.zip")

    def read(disk,offset,n):
        if offset>=sizes[disk]:
            return read(disk+1,offset-sizes[disk],n)
        now=min(n,sizes[disk]-offset)
        raw,entry=fetch_slice(filenames[disk],offset,now,sizes[disk])
        requests.append(entry)
        return raw if now==n else raw+read(disk+1,0,n-now)

    head=read(current,start,30)
    vals=struct.unpack("<4s5H3I2H",head)
    if vals[0]!=b"PK\x03\x04" or vals[3]!=fields[4] or fields[9]>MAX_RANGE:
        raise ValueError("bad or oversized audio member")
    packed=read(current,start+30+vals[-2]+vals[-1],fields[8])
    if fields[4]==0:
        raw=packed
    elif fields[4]==8:
        dec=zlib.decompressobj(-15)
        raw=dec.decompress(packed,fields[9]+1)
        if not dec.eof:
            raise ValueError("invalid WAV deflate payload")
    else:
        raise ValueError("unsupported ZIP compression")
    if len(raw)!=fields[9] or zlib.crc32(raw)!=fields[7]:
        raise ValueError("ZIP member CRC or size mismatch")
    return raw,requests


def text_mapping(root,data):
    text=(root/"ramtags").read_text(encoding="utf8").splitlines()
    tags=defaultdict(list)
    canon=lambda v:" ".join(v.strip().casefold().split())
    for j,tag in enumerate(text):
        tags[canon(tag)].append(j)
    mids=defaultdict(list)
    with (data/"papers/class-descriptions-boxable.csv").open(encoding="utf8",newline="") as f:
        for m,name in csv.reader(f):
            mids[canon(name)].append(m)
    return dict(output_tags=len(text),scope="exact normalized string candidates only; semantic/MID identity unverified",
                exact_one_to_one=[dict(mid=ms[0],tag_index=tags[name][0],name=name) for name,ms in mids.items() if len(ms)==len(tags.get(name,[]))==1],
                ambiguous=[dict(mids=ms,tag_indices=tags[name],name=name) for name,ms in mids.items() if tags.get(name) and (len(ms)>1 or len(tags[name])>1)],
                missing=[dict(mid=m,name=name) for name,ms in mids.items() if not tags.get(name) for m in ms])


def run(root,data,out):
    start=time.perf_counter()
    out.mkdir(parents=True,exist_ok=False)
    (out/"wav").mkdir()
    registry=json.loads((root/"fsdrecord").read_bytes())
    entries={f["key"]:f for f in registry["files"]}
    checks=[]
    for name,alias in (("ground_truth","ground"),("metadata","metadata")):
        f=f"FSD50K.{name}.zip"
        raw=(root/alias).read_bytes()
        if f"md5:{md5(raw).hexdigest()}"!=entries[f]["checksum"]:
            raise ValueError(f"Zenodo archive checksum mismatch: {f}")
        checks.append(dict(file=f,bytes=len(raw),publisher_md5=entries[f]["checksum"],sha256=digest(root/alias)))
    with zipfile.ZipFile(root/"ground") as z:
        vocab=list(csv.reader(z.read("FSD50K.ground_truth/vocabulary.csv").decode().splitlines()))
        eval_rows=list(csv.DictReader(z.read("FSD50K.ground_truth/eval.csv").decode().splitlines()))
        dev_rows=list(csv.DictReader(z.read("FSD50K.ground_truth/dev.csv").decode().splitlines()))
    with zipfile.ZipFile(root/"metadata") as z:
        meta=json.loads(z.read("FSD50K.metadata/eval_clips_info_FSD50K.json"))
    eval_by_id={r["fname"]:r for r in eval_rows}
    dev_ids={r["fname"] for r in dev_rows}
    if len(eval_by_id)!=len(eval_rows) or set(eval_by_id)&dev_ids:
        raise ValueError("FSD split leakage")
    onto=json.loads((root/"ontology").read_bytes())
    all_nodes={r["id"] for r in onto}
    audio_mids={r[2] for r in vocab}
    edges={(r["id"],c) for r in onto for c in r["child_ids"]}
    if not all(c in all_nodes for _,c in edges) or not audio_mids<=all_nodes:
        raise ValueError("AudioSet ontology is missing release IDs")
    induced={(p,c) for p,c in edges if p in audio_mids and c in audio_mids}
    out_by_mid={r["mid"]:r for r in csv.DictReader((root/"classindex").read_text(encoding="utf8").splitlines())}
    config=json.loads((root/"ast/config.json").read_bytes())
    overlap=[]
    alias_mismatches=[]
    for m in sorted(audio_mids & out_by_mid.keys()):
        row=out_by_mid[m]
        label=config["id2label"][row["index"]]
        mapping=dict(mid=m,out=int(row["index"]),official_AudioSet_label=row["display_name"],model_label=label)
        if label!=row["display_name"]:
            alias_mismatches.append(mapping)
        else:
            overlap.append(mapping)
    oi=set((P2/"evidence/mid-order.txt").read_text(encoding="utf8").splitlines())
    metadata=dict(zenodo_doi=registry["doi"],checks=checks,ontology_sha256=digest(root/"ontology"),
                  audio_class_index_sha256=digest(root/"classindex"),
                  full_ontology=topology(all_nodes,edges),fsd_native_edge_induced=topology(audio_mids,induced),
                  split_counts=dict(Counter(r["split"] for r in dev_rows),eval=len(eval_rows)),
                  eval_multilabel=sum("," in r["mids"] for r in eval_rows),identifier_overlap_with_openimages=sorted(oi&audio_mids),
                  image_overlap="different modalities; WAV ID axis only",eval_license_counts=Counter(v["license"] for v in meta.values()),
                  disk_bytes={"full_development_audio":sum(f["size"] for n,f in entries.items() if "dev_audio" in n),
                              "full_evaluation_audio":sum(f["size"] for n,f in entries.items() if "eval_audio" in n)},
                  ast_alignment=dict(verified_index_and_name=overlap,display_disagreements=alias_mismatches,
                                     absent_from_head=sorted(audio_mids-out_by_mid.keys()),total_head=len(config["id2label"])),
                  ram_string_mapping=text_mapping(root,data))
    dump(out/"domains.json",metadata)
    samples=(RUN/"fsd-samples.txt").read_text(encoding="utf8").split()
    selected=[dict(id=i,title=meta[i]["title"],license=meta[i]["license"],mids=eval_by_id[i]["mids"].split(",")) for i in samples]
    if len(set(samples))!=16 or any("/publicdomain/zero/" not in r["license"] for r in selected):
        raise ValueError("audio samples must be CC0")
    dump(out/"sample-lock.json",dict(purpose="non-musical ambient/foley sounds, FSD50K eval-only I/O smoke",
                                    fixed_ids_sha256=digest(RUN/"fsd-samples.txt"),samples=selected))
    sizes=[entries[f"FSD50K.eval_audio.{suffix}"]["size"] for suffix in ("z01","zip")]
    catalog,requests=addresses(sizes)

    def get(item):
        iid=item["id"]
        raw,details=read_clip(catalog[iid+".wav"],sizes)
        dst=out/"wav"/(iid+".wav")
        dst.write_bytes(raw)
        with wave.open(BytesIO(raw),"rb") as f:
            channels,rate,width,frames=f.getnchannels(),f.getframerate(),f.getsampwidth(),f.getnframes()
            if width!=2 or channels!=1 or frames<=0:
                raise ValueError(f"unexpected PCM format {iid}")
            signal=np.frombuffer(f.readframes(frames),dtype="<i2").astype(np.float32)/32768
        divisor=gcd(16000,rate)
        signal=resample_poly(signal,16000//divisor,rate//divisor).astype(np.float32)
        return dict(item,sha256=digest(dst),bytes=len(raw),rate=rate,duration_s=frames/rate,ranges=details),signal

    rows,values,failures=[],[],[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs=[pool.submit(get,item) for item in selected]
        for item,job in zip(selected,jobs):
            try:
                row,signal=job.result()
                rows.append(row)
                values.append(signal)
            except (OSError,ValueError,KeyError) as exc:
                failures.append(dict(id=item["id"],error=str(exc)))
    dump(out/"audio-sample.json",dict(rows=rows,failures=failures,central_requests=requests))
    if len(rows)!=16:
        raise RuntimeError(f"only {len(rows)}/16 approved audio files were accessible")
    import torch
    from transformers import AutoFeatureExtractor, AutoModelForAudioClassification, __version__
    api=json.loads((root/"astapi").read_bytes())
    expected=next(r["lfs"]["sha256"] for r in api["siblings"] if r["rfilename"]=="model.safetensors")
    actual=digest(root/"ast/model.safetensors")
    if actual!=expected or api["sha"]!=REV:
        raise ValueError("AST source weight digest mismatch")
    extractor=AutoFeatureExtractor.from_pretrained(root/"ast",local_files_only=True)
    device="cuda" if torch.cuda.is_available() else "cpu"
    model=AutoModelForAudioClassification.from_pretrained(root/"ast",local_files_only=True,use_safetensors=True).to(device).eval()
    logits=[]
    with torch.inference_mode():
        for i in range(0,16,4):
            batch=extractor(values[i:i+4],sampling_rate=16000,return_tensors="pt").to(device)
            logits.append(model(**batch).logits.cpu().numpy())
    raw=np.concatenate(logits)
    if raw.shape!=(16,527) or not np.isfinite(raw).all():
        raise ValueError("unexpected AST head shape or values")
    linked=np.array([r["out"] for r in overlap])
    np.savez(out/"ast-scores.npz",ids=np.array([r["id"] for r in rows]),logits_audio527=raw,
             audio_mid=np.array([r["mid"] for r in overlap]), audio_indices=linked,
             sigmoid_fsd_overlap=(1/(1+np.exp(-raw[:,linked]))).astype(np.float32))
    dump(out/"inference.json",dict(model=MODEL,revision=REV,actual_sha256=actual,publisher_sha256=expected,
                                   artifact_sha256=digest(out/"ast-scores.npz"),head_shape=list(raw.shape),
                                   linked_mids=len(linked),device=device,transformers=__version__,
                                   local_audio_bytes=sum(r["bytes"] for r in rows),seconds=time.perf_counter()-start))
    print(f"FSD50K 16 CC0 ambient clips verified and AST {raw.shape} logits saved; {len(linked)} verified dataset MIDs",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for flag in ("external","data","out"):
        p.add_argument(f"--{flag}",required=True,type=Path)
    a=p.parse_args()
    run(a.external,a.data,a.out)
