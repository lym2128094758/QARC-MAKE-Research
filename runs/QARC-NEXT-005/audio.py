"""Validate the previous AST frontend and run a development-only CC0 audio pilot."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
from http.client import IncompleteRead
from io import BytesIO
import json
from math import gcd
from pathlib import Path
import re
import struct
from threading import Lock
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import warnings
import wave
import zipfile
import zlib

import numpy as np
from scipy.signal import resample_poly
from scipy.special import expit
import torch
import torchaudio
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
from transformers.models.audio_spectrogram_transformer import feature_extraction_audio_spectrogram_transformer as frontend

from shared import LOCK, P4, SCALE, TAUS, Scores, audit_pick, checked, digest, dump, lattice, marginal, reference, save_rows, trial
from domain import topology, MAX_RANGE, ZENODO
from qarc_v2.model import Hierarchy

ALLOW = re.compile(r"\b(door|water|rain|wind|footsteps?|keyboard|typing|wood|paper|squeak|splash|drip|pour|creak|knock|ocean|waves|thunder|river|stream|puddle|shower|flush|drain|faucet|sink|drill|bicycle|train|motor|fan|engine|dog|bird|frog|insect)\b", re.I)
DENY = re.compile(r"music|melod|song|singing|instrument|rhythm|guitar|piano|drum|violin|flute|chord|chime|organ\b|bass\b|beat\b|radio|television|voice|speech|talking|vocal|lyrics?|remix|synth|concert|sample pack", re.I)
RANGE_LOCK=Lock()
NEXT_REQUEST=0.
RANGE_RETRIES=[]


def fetch_slice(name,offset,size,total):
    """Client-wide pacing, honor Retry-After, and only read the approved range."""
    global NEXT_REQUEST
    if size<1 or size>MAX_RANGE or offset<0 or offset+size>total:
        raise ValueError("invalid approved range")
    last=offset+size-1
    url=ZENODO+name
    for attempt in range(3):
        with RANGE_LOCK:
            time.sleep(max(0,NEXT_REQUEST-time.monotonic()))
            NEXT_REQUEST=time.monotonic()+.82
        try:
            req=Request(f"{url}?download=1&qarc_range={offset}-{last}",
                        headers={"Range":f"bytes={offset}-{last}","User-Agent":"QARC research asset preflight/1.0"})
            with urlopen(req,timeout=25) as res:
                if res.status!=206 or res.headers.get("Content-Range")!=f"bytes {offset}-{last}/{total}":
                    raise OSError(f"range gate returned {res.status} {res.headers.get('Content-Range')}")
                raw=res.read(size)
            if len(raw)!=size:
                raise IncompleteRead(raw,size-len(raw))
            return raw,dict(url=url,start=offset,end=last,status=206,bytes=len(raw),attempts=attempt+1)
        except (HTTPError,URLError,IncompleteRead,OSError) as e:
            code=getattr(e,"code",None)
            RANGE_RETRIES.append(dict(url=url,start=offset,end=last,attempt=attempt+1,code=code,error=str(e)))
            if code==429:
                delay=e.headers.get("Retry-After","")
                with RANGE_LOCK:
                    NEXT_REQUEST=max(NEXT_REQUEST,time.monotonic()+max(float(delay) if delay.isdigit() else 0.,20.*(attempt+1)))
            if attempt==2 or code in {403,404,410}:
                raise OSError(f"{url} bytes={offset}-{last}: {e}") from e
    raise RuntimeError("unreachable range failure")


def salt(s):
    return sha256(f"{LOCK['audio']['seed']}:{s}".encode()).hexdigest()


def wave_data(raw):
    with wave.open(BytesIO(raw), "rb") as f:
        channels, width, rate, count = f.getnchannels(), f.getsampwidth(), f.getframerate(), f.getnframes()
        if channels != 1 or width != 2 or count == 0:
            raise ValueError("expected nonempty mono PCM16")
        b = f.readframes(count)
    pcm = np.frombuffer(b, dtype="<i2").astype(np.float32)/32768
    if not np.any(pcm) or not 8000 <= rate <= 192000:
        raise ValueError("invalid or silent waveform")
    div = gcd(16000, rate)
    wav = resample_poly(pcm, 16000//div, rate//div).astype(np.float32)
    return wav, dict(channels=channels, rate=rate, sample_width=width, duration=count/rate,
                     source_peak=float(np.abs(pcm).max()), resampled_peak=float(np.abs(wav).max()),
                     source_pcm_sha256=sha256(b).hexdigest())


def infer(model, device, features):
    with torch.inference_mode():
        return model(input_values=features.to(device)).logits.detach().cpu().numpy()


def diagnose(n4, out, proc, model, device):
    rows = json.loads((P4/"evidence/domain-audio-sample.json").read_bytes())["rows"]
    old = n4/"domain/ast-scores.npz"
    checked(old, "previous_ast_scores")
    with np.load(old, allow_pickle=False) as f:
        ids, logits = f["ids"].tolist(), f["logits_audio527"]
    waveforms, records, ref = [], [], []
    for row in rows:
        path = n4/"domain/wav"/f"{row['id']}.wav"
        if digest(path) != row["sha256"]:
            raise ValueError("previous audio bytes changed")
        signal, meta = wave_data(path.read_bytes())
        waveforms.append(signal)
        feat = torchaudio.compliance.kaldi.fbank(torch.from_numpy(signal).unsqueeze(0),
            sample_frequency=16000, window_type="hanning", num_mel_bins=128, dither=0,
            frame_length=25, frame_shift=10)
        n = len(feat)
        padded = torch.nn.functional.pad(feat[:1024], (0, 0, 0, max(1024-n, 0)))
        ref.append((padded-proc.mean)/(2*proc.std))
        records.append(dict(id=row["id"], frames=n, padding=max(1024-n,0), truncated=max(n-1024,0), **meta))
    direct = torch.stack(ref)
    values = proc(waveforms, sampling_rate=16000, return_tensors="pt")["input_values"]
    flag = frontend.is_speech_available
    try:
        frontend.is_speech_available = lambda: False
        with warnings.catch_warnings(record=True) as warns:
            warnings.simplefilter("always")
            alt = AutoFeatureExtractor.from_pretrained(n4/"external/ast", local_files_only=True)
            nv = alt(waveforms, sampling_rate=16000, return_tensors="pt")["input_values"]
        zero = np.flatnonzero(np.all(alt.mel_filters == 0, axis=0)).tolist()
    finally:
        frontend.is_speech_available = flag
    p, q, a = (infer(model, device, feat) for feat in (values, direct, nv))
    for j, r in enumerate(records):
        r.update(kaldi_feature_delta=float((values[j]-direct[j]).abs().max()),
                 numpy_feature_delta=float((values[j]-nv[j]).abs().max()),
                 numpy_logit_delta=float(np.abs(a[j]-p[j]).max()),
                 numpy_vs_saved_delta=float(np.abs(a[j]-logits[ids.index(r["id"])]).max()))
    featdelta, logitdelta = float((values-direct).abs().max()), float(np.abs(p-q).max())
    passed = featdelta<=1e-5 and logitdelta<=1e-5 and np.isfinite(p).all() and tuple(values.shape)==(16,1024,128)
    dump(out/"frontend.json", dict(passed=bool(passed), torchaudio=torchaudio.__version__, zero_numpy_mel_bins=zero,
         warning=[str(w.message) for w in warns], feature_max_delta=featdelta, logits_max_delta=logitdelta,
         shape=list(values.shape), head=list(p.shape), processor=proc.to_dict(), records=records,
         reference="direct TorchAudio Kaldi fbank with explicit right padding, truncation and normalization"))
    if not passed:
        raise ArithmeticError("unresolved AST frontend mismatch")
    print(f"AST original 16: direct Kaldi max difference {featdelta:.3g}; NumPy zero mel bins {zero}", flush=True)
    return {r["source_pcm_sha256"] for r in records}


def archive(n4):
    entries = {r["key"]: r for r in json.loads((n4/"external/fsdrecord").read_bytes())["files"]}
    names = [f"FSD50K.dev_audio.z{i:02d}" for i in range(1,6)]+["FSD50K.dev_audio.zip"]
    sizes = [entries[n]["size"] for n in names]
    tail, req = fetch_slice(names[-1], sizes[-1]-65557, 65557, sizes[-1])
    pos = tail.rfind(b"PK\x05\x06")
    if pos < 0:
        raise ValueError("ZIP directory absent")
    _, disk, cd_disk, n0, n, size, start, comment = struct.unpack_from("<4s4H2IH",tail,pos)
    if disk!=len(names)-1 or cd_disk!=disk or n0!=n or n<40000 or pos+22+comment!=len(tail):
        raise ValueError(f"unexpected development ZIP volumes {disk}/{cd_disk}/{n0}/{n}")
    central, req2 = fetch_slice(names[-1], start, size, sizes[-1])
    catalog, at = {}, 0
    for _ in range(n):
        r = struct.unpack_from("<4s6H3I5H2I",central,at)
        if r[0] != b"PK\x01\x02":
            raise ValueError("bad development directory")
        nl,xl,cl = r[10:13]
        path = central[at+46:at+46+nl].decode().rsplit("/",1)[-1]
        if path.endswith(".wav"):
            catalog[path[:-4]]=r
        at += 46+nl+xl+cl
    return names,sizes,catalog,[req,req2]


def member(fields, names, sizes):
    requests=[]

    def read(disk, off, n):
        if off >= sizes[disk]:
            return read(disk+1,off-sizes[disk],n)
        count=min(n,sizes[disk]-off)
        value,req=fetch_slice(names[disk],off,count,sizes[disk])
        requests.append(req)
        return value if count==n else value+read(disk+1,0,n-count)

    disk,start=fields[13],fields[16]
    local=struct.unpack("<4s5H3I2H",read(disk,start,30))
    if local[0]!=b"PK\x03\x04" or local[3]!=fields[4] or fields[9]>MAX_RANGE:
        raise ValueError("invalid approved WAV member")
    packed=read(disk,start+30+local[-2]+local[-1],fields[8])
    if fields[4]==0:
        raw=packed
    elif fields[4]==8:
        decoder=zlib.decompressobj(-15)
        raw=decoder.decompress(packed,fields[9]+1)
        if not decoder.eof:
            raise ValueError("truncated member")
    else:
        raise ValueError("unsupported member codec")
    if len(raw)!=fields[9] or zlib.crc32(raw)!=fields[7]:
        raise ValueError("WAV member CRC or size mismatch")
    return raw, requests


def metadata(n4,catalog,out):
    al=json.loads((P4/"evidence/domain-domains.json").read_bytes())["ast_alignment"]
    mapped=sorted(al["verified_index_and_name"],key=lambda r:r["mid"])
    official={r["mid"]:r for r in csv.DictReader((n4/"external/classindex").read_text(encoding="utf8").splitlines())}
    config=json.loads((n4/"external/ast/config.json").read_bytes())
    if len(mapped)!=192 or len(al["absent_from_head"])!=8 or len(official)!=527 or len(config["id2label"])!=527:
        raise ValueError("unexpected AST label axis")
    for r in mapped:
        if int(official[r["mid"]]["index"])!=r["out"] or config["id2label"][str(r["out"])]!=r["official_AudioSet_label"]:
            raise ValueError("disagreement on AST native MID index")
    mids={r["mid"] for r in mapped}
    onto=json.loads((n4/"external/ontology").read_bytes())
    edges={(r["id"],c) for r in onto for c in r["child_ids"]}
    direct=sorted((a,b) for a,b in edges if a in mids and b in mids)
    dump(out/"ontology.json",dict(**topology(mids,direct),native_edges=direct,excluded_mids=al["absent_from_head"],
                                  scope="direct class-taxonomy edges; no invented or transitive bridging edges"))
    music={"/m/04rlf"}
    while extra:=(set(b for a,b in edges if a in music)-music):
        music.update(extra)
    with zipfile.ZipFile(n4/"external/ground") as z:
        dev=list(csv.DictReader(z.read("FSD50K.ground_truth/dev.csv").decode().splitlines()))
        eval_ids={r["fname"] for r in csv.DictReader(z.read("FSD50K.ground_truth/eval.csv").decode().splitlines())}
    with zipfile.ZipFile(n4/"external/metadata") as z:
        meta=json.loads(z.read("FSD50K.metadata/dev_clips_info_FSD50K.json"))
    pools=defaultdict(list)
    excluded=Counter()
    for r in dev:
        i=r["fname"]; info=meta.get(i,{}); labels=set(r["mids"].split(","))
        text=" ".join((info.get("title",""),info.get("description","")," ".join(info.get("tags",[])),r["labels"].replace("_"," ")))
        if i in eval_ids or "/publicdomain/zero/" not in info.get("license","") or not info.get("uploader"):
            excluded["non_CC0_or_no_source_or_eval"]+=1
        elif not ALLOW.search(text) or DENY.search(text) or labels.intersection(music):
            excluded["outside_vetted_scope"]+=1
        elif i not in catalog or catalog[i][9]>MAX_RANGE or not labels.intersection(mids):
            excluded["absent_or_oversize_or_unmapped"]+=1
        else:
            uploader=salt("uploader:"+info["uploader"].casefold())
            title=re.sub(r"[^a-z ]","",info["title"].lower().rsplit(".",1)[0]).strip()
            group=salt(uploader+":"+title)
            role="fit" if int(uploader[:8],16)%4==0 else "analysis"
            pools[role].append(dict(id=i,role=role,mids=sorted(labels),source_split=r["split"],
                                    source_group=group,uploader_group=uploader,license=info["license"]))
    for role,items in pools.items():
        items.sort(key=lambda r:salt(role+":"+r["id"]))
    dump(out/"sampling-pool.json",dict(excluded=excluded,roles={k:len(v) for k,v in pools.items()},
        uploader_groups={k:len({r["uploader_group"] for r in v}) for k,v in pools.items()},released_eval_ids_excluded=len(eval_ids),
        candidates=pools))
    return mapped,direct,pools


class AudioGraph:
    def __init__(self,mids,edges):
        self.mids=mids;self.n=len(mids);lookup={m:i for i,m in enumerate(mids)}
        self.reference=Hierarchy(self.n,[(lookup[a],lookup[b],".10") for a,b in edges])
        self.ep,self.ec=np.array([(a,b) for a,b,_ in self.reference.edges],dtype=int).T
        self.p,self.c,self.d=np.array([(a,b,int(d*SCALE)) for a in range(self.n)
                                      for b,d in self.reference.distances(a).items() if a!=b],dtype=np.int64).T
        self.comparable=[set() for _ in mids]
        for a,b in zip(self.p,self.c):
            self.comparable[a].add(b);self.comparable[b].add(a)
        self.components=np.arange(self.n)
        depth=[0]*self.n
        layers=defaultdict(list)
        for a in self.reference.order:
            for b,_ in self.reference.outgoing[a]:
                self.components[self.components==self.components[b]]=self.components[a]
                depth[b]=max(depth[b],depth[a]+1)
                layers[depth[a]].append((a,b))
        self.layers=[np.array(x).T for _,x in sorted(layers.items())]

    def witness(self,lo,hi):
        z=hi.copy()
        for a,b in self.layers:
            np.minimum.at(z,b,z[a]+SCALE//10)
        return None if np.any(z<lo) else z

    def verify(self,z,lo,hi):
        return bool(np.all((z>=lo)&(z<=hi)) and np.all(z[self.ec]-z[self.ep]<=SCALE//10))


def run(n4,out,cache=None):
    start=time.perf_counter()
    out.mkdir(parents=True,exist_ok=False)
    ex=n4/"external"
    for f,key in (("metadata","fsd_metadata"),("ground","fsd_ground"),("ontology","audio_ontology"),
                  ("classindex","audio_labels"),("fsdrecord","fsd_release"),("ast/model.safetensors","ast_model"),
                  ("ast/config.json","ast_config"),("ast/preprocessor_config.json","ast_processor")):
        checked(ex/f,key)
    torch.set_num_threads(3)
    if not frontend.is_speech_available():
        raise RuntimeError("TorchAudio Kaldi unavailable")
    proc=AutoFeatureExtractor.from_pretrained(ex/"ast",local_files_only=True)
    device="cuda" if torch.cuda.is_available() else "cpu"
    model=AutoModelForAudioClassification.from_pretrained(ex/"ast",local_files_only=True,use_safetensors=True).to(device).eval()
    fingerprints=diagnose(n4,out,proc,model,device)
    names,sizes,catalog,central=archive(n4)
    mapped,edges,pools=metadata(n4,catalog,out)
    print("Selected non-musical pools: "+str({k:len(v) for k,v in pools.items()}),flush=True)
    dump(out/"archive.json",dict(volumes=dict(zip(names,sizes)),members=len(catalog),requests=central))
    graph=AudioGraph(tuple(r["mid"] for r in mapped),edges)
    offset=[r["out"] for r in mapped]
    downloaded,logits,failures={}, {}, []
    other_authors=set()
    for role,target in (("fit",LOCK["audio"]["fit_n"]),("analysis",LOCK["audio"]["eval_n"])):
        selected=[]; scores=[]; cursor=0; families=set(); authors=Counter()
        root=out/f"wav-{role}";root.mkdir()
        known={}
        if cache and (cache/f"{role}-media.json").exists():
            known={r["id"]:r for r in json.loads((cache/f"{role}-media.json").read_bytes())["rows"]}

        def acquire(r):
            if r["id"] in known:
                old=known[r["id"]]
                path=cache/f"wav-{role}"/f"{r['id']}.wav"
                if digest(path)!=old["sha256"]:
                    raise ValueError("previously validated cache bytes changed")
                raw=path.read_bytes()
                signal,meta=wave_data(raw)
                return raw,signal,dict(r,**meta,bytes=len(raw),sha256=old["sha256"],ranges=old["ranges"],reused=True)
            raw,ranges=member(catalog[r["id"]],names,sizes)
            signal,meta=wave_data(raw)
            if len(signal)<400:
                raise ValueError("too few samples for fbank")
            return raw,signal,dict(r,**meta,bytes=len(raw),sha256=sha256(raw).hexdigest(),ranges=ranges)

        pool_order=[r for r in pools[role] if r["id"] in known]+[r for r in pools[role] if r["id"] not in known]
        with ThreadPoolExecutor(max_workers=4) as pool:
            while len(selected)<target and cursor<len(pool_order) and time.perf_counter()-start<LOCK["stop"]["media_wall_seconds"]:
                chosen=[]; batch_families=set()
                while cursor<len(pool_order) and len(chosen)<min(target-len(selected),16):
                    r=pool_order[cursor];cursor+=1
                    if r["source_group"] in families|batch_families or r["uploader_group"] in other_authors or authors[r["uploader_group"]]>=5:
                        continue
                    batch_families.add(r["source_group"]);chosen.append(r)
                signals=[]
                for r,job in zip(chosen,[pool.submit(acquire,i) for i in chosen]):
                    try:
                        raw,signal,rec=job.result(); ph=rec["source_pcm_sha256"]
                        if ph in fingerprints or authors[r["uploader_group"]]>=5:
                            failures.append(dict(id=r["id"],role=role,reason="duplicate source PCM or uploader cap"));continue
                        (root/f"{r['id']}.wav").write_bytes(raw)
                        fingerprints.add(ph);families.add(r["source_group"]);authors[r["uploader_group"]]+=1
                        selected.append(rec);signals.append(signal)
                    except (OSError,ValueError,KeyError) as exc:
                        failures.append(dict(id=r["id"],role=role,reason=str(exc)))
                for j in range(0,len(signals),4):
                    batch=proc(signals[j:j+4],sampling_rate=16000,return_tensors="pt")["input_values"]
                    result=infer(model,device,batch)
                    if result.shape[1]!=527 or not np.isfinite(result).all():
                        raise ArithmeticError("nonfinite AST score")
                    scores.extend(result)
                dump(out/f"{role}-media.json",dict(rows=selected,failures=[r for r in failures if r["role"]==role]))
                dump(out/"range-retries.json",RANGE_RETRIES)
                if scores:
                    np.savez(out/f"{role}-logits.npz",ids=[r["id"] for r in selected],logits_527=np.asarray(scores),
                             verified_indices=offset,verified_mids=graph.mids)
                print(f"AST {role}: {len(scores)}/{target}, {len(failures)} exclusions since candidate lock, {time.perf_counter()-start:.1f}s",flush=True)
        other_authors.update(authors)
        downloaded[role]=selected
        logits[role]=np.array(scores,dtype=np.float32)
        if len(scores):
            np.savez(out/f"{role}-logits.npz",ids=[r["id"] for r in selected],logits_527=logits[role],
                     verified_indices=offset,verified_mids=graph.mids)
    fit,analysis=logits["fit"],logits["analysis"]
    if len(fit)<16 or len(analysis)<16:
        dump(out/"summary.json",dict(fit=len(fit),analysis=len(analysis),blocker="fewer than 16 vetted clips per role",failures=failures))
        return
    fit=fit[:,offset].astype(float);raw=analysis[:,offset].astype(float)
    mu,sigma=float(fit.mean()),float(fit.std())
    maps={"native":expit(raw),"standardized":expit((raw-mu)/sigma)}
    queries={k:np.argsort(-v,axis=1,kind="stable")[:,:8] for k,v in maps.items()}
    events=defaultdict(list);checked_cases=[];errors=[]
    for name,v in maps.items():
        ints,_=lattice(v)
        for i,r in enumerate(downloaded["analysis"]):
            state=Scores(graph,ints[i])
            for k in (1,4,8):
                unique={}
                for track,q in (("fixed_native",queries["native"][i,:k]),("own",queries[name][i,:k])):
                    unique.setdefault(tuple(map(int,q)),[]).append(track)
                for q,tracks in unique.items():
                    for t,tau in enumerate(TAUS):
                        row=trial(state,r["id"],i,q,t,tau)
                        row.update(mapping=name,tracks=tracks,positive_query=sum(graph.mids[j] in r["mids"] for j in q))
                        events[name,k,t].append(row)
        for k in (1,4,8):
            for t in range(3):
                for r in audit_pick(events[name,k,t],3,("audio",name,k,t)):
                    try:
                        reference(graph,r,ints[r["i"]])
                        checked_cases.append(dict(id=r["id"],mapping=name,k=k,t=t))
                    except ArithmeticError as e:
                        errors.append(dict(row=r,error=str(e)))
    cells=[]
    for (name,k,t),rows in events.items():
        for track in ("fixed_native","own"):
            sub=[r for r in rows if track in r["tracks"]]
            cells.append(dict(mapping=name,k=k,t=t,track=track,**marginal(sub),
                              query_positive_rows=sum(r["positive_query"]>0 for r in sub),
                              query_positive_cells=sum(r["positive_query"] for r in sub)))
    save_rows(out/"analysis-outcomes.jsonl.gz",[r for rows in events.values() for r in rows])
    dump(out/"summary.json",dict(fit=len(fit),analysis=len(analysis),fit_mean=mu,fit_std=sigma,cells=cells,
         unique_mapping_image_query_budget_count=sum(map(len,events.values())),checks=checked_cases,
         download_exclusions=failures,errors=errors,seconds=time.perf_counter()-start,device=device,
         fit_logits_sha256=digest(out/"fit-logits.npz"),analysis_logits_sha256=digest(out/"analysis-logits.npz")))
    if errors:
        raise ArithmeticError("audio audit failures retained")


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--n4",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--cache",type=Path)
    a=p.parse_args();run(a.n4,a.out,a.cache)
