"""Prepare unscored holdout pixels, reviewing near matches after a fixed rejection rule."""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import time
from urllib.error import HTTPError,URLError
from urllib.request import Request,urlopen

import numpy as np
from PIL import Image,ImageDraw,ImageOps
from scipy.fft import dctn

from shared import RUN,P2,LOCK,checked,digest,dump,read_csv


def stable(key):
    return sha256(f"{LOCK['holdout']['seed']}:{key}".encode()).hexdigest()


def image_fingerprints(image):
    gray=ImageOps.exif_transpose(image).convert("L")
    arr=np.asarray(gray.resize((32,32),Image.Resampling.LANCZOS),dtype=float)
    bands=dctn(arr,type=2,norm="ortho")[:8,:8].ravel()
    ph=bands>np.median(bands[1:]); ph[0]=False
    dh=np.asarray(gray.resize((9,8),Image.Resampling.LANCZOS))
    return tuple(int.from_bytes(np.packbits(x).tobytes(),"big") for x in (ph,(dh[:,1:]>dh[:,:-1]).ravel()))


def metadata(path,labels,old,mids,roots):
    pos,neg,group=Counter(),Counter(),{}
    with labels.open(encoding="utf-8-sig",newline="") as stream:
        for r in csv.DictReader(stream):
            mid,iid=r["LabelName"],r["ImageID"]
            if mid not in mids:
                continue
            if r["Confidence"]=="1":
                pos[iid]+=1
                root=roots[mid]
                group[iid]=min(group.get(iid,root),root)
            elif r["Confidence"]=="0":
                neg[iid]+=1
            else:
                raise ValueError("unexpected Open Images confidence")
    all_rows=read_csv(path)
    groups=defaultdict(list)
    excluded=Counter()
    checked_ids=set()
    for r in all_rows:
        i=r["ImageID"]
        if i in checked_ids:
            raise ValueError("duplicate metadata image ID")
        checked_ids.add(i)
        if i in old:
            excluded["exploration_id"]+=1
        elif r["License"]!="https://creativecommons.org/licenses/by/2.0/":
            excluded["license"]+=1
        else:
            groups[group.get(i,"no_positive_label")].append(dict(id=i,pos=pos[i],neg=neg[i],license=r["License"]))
    for items in groups.values():
        items.sort(key=lambda r:stable(r["id"]))
    return groups,dict(total=len(all_rows),excluded=excluded,eligible=sum(map(len,groups.values())),
                       image_metadata_sha256=digest(path),annotations_sha256=digest(labels),
                       columns=list(all_rows[0]),with_any_known=sum(pos[i]+neg[i]>0 for rows in groups.values() for i in [r["id"] for r in rows]))


def allocate(groups,target):
    extra=target-len(groups)
    total=sum(len(x)-1 for x in groups.values())
    if extra<0 or extra>total:
        raise ValueError("target outside eligible stratification")
    products={k:extra*(len(g)-1) for k,g in groups.items()}
    n={k:1+p//total for k,p in products.items()}
    for k in sorted(n,key=lambda k:(-(products[k]%total),k))[:target-sum(n.values())]:
        n[k]+=1
    return n


def download(root,split,row):
    i=row["id"]
    url=f"https://open-images-dataset.s3.amazonaws.com/{split}/{i}.jpg"
    path=root/split/f"{i}.jpg"
    failures=[]
    for attempt in range(1,3):
        try:
            req=Request(url,headers={"User-Agent":"QARC research holdout preparation/1.0"})
            with urlopen(req,timeout=13) as res:
                size=int(res.headers.get("Content-Length",-1))
                raw=res.read(15_000_001)
            if len(raw)>15_000_000 or (size>=0 and size!=len(raw)):
                raise ValueError("image content-length")
            with Image.open(BytesIO(raw)) as image:
                image.load()
                if image.format!="JPEG" or max(image.size)>1024:
                    raise ValueError("CVDF format or size")
                ph,dh=image_fingerprints(image)
                dim=list(image.size)
            path.write_bytes(raw)
            return dict(row,url=url,sha256=sha256(raw).hexdigest(),phash=ph,dhash=dh,bytes=len(raw),
                        dimensions=dim,attempts=attempt,prior_failures=failures,status="downloaded")
        except (URLError,OSError,ValueError) as err:
            failures.append(dict(attempt=attempt,error=str(err),http=err.code if isinstance(err,HTTPError) else None))
            if isinstance(err,HTTPError) and err.code in (400,403,404,410):
                break
    return dict(row,url=url,errors=failures,status="unavailable")


def main(data,assets,out,smoke):
    start=time.perf_counter()
    out.mkdir(parents=True,exist_ok=False)
    for split in ("test","validation"):
        (out/split).mkdir()
    sources={"test":(assets/"input/test-images-with-rotation.csv",assets/"input/test-annotations-human-imagelabels-boxable.csv"),
             "validation":(data/"papers/validation-images-with-rotation.full.csv",data/"papers/validation-annotations-human-imagelabels-boxable.csv")}
    for p,key in zip(sources["test"],("test-images-with-rotation.csv","test-annotations-human-imagelabels-boxable.csv")):
        checked(p,key)
    for p,key in zip(sources["validation"],("validation_images","validation_labels")):
        checked(p,key)
    hierarchy=data/"papers/bbox_labels_600_hierarchy.json"
    checked(hierarchy,"hierarchy")
    mids=set((P2/"evidence/mid-order.txt").read_text(encoding="utf8").splitlines())
    roots={m:m for m in mids}
    found=defaultdict(set)

    def walk(record,root=None):
        m=record["LabelName"]
        if m in mids:
            root=root or m
            found[m].add(root)
        for child in record.get("Subcategory",[]):
            walk(child,root)

    walk(json.loads(hierarchy.read_bytes()))
    roots.update({m:min(v) for m,v in found.items()})
    old_manifest=P2/"evidence/cohort-keys.csv"
    checked(old_manifest,"exploration_ids")
    old=read_csv(old_manifest)
    old_ids={r["ImageID"] for r in old}
    cap=6000
    phash=np.zeros(len(old)+cap,dtype=np.uint64)
    dhash=np.zeros_like(phash)
    index=[]
    byte_keys={}
    path_by_id={}
    receipt={}
    groups={}

    def old_hash(r):
        p=data/"images"/f"{r['ImageID']}.jpg"
        if digest(p)!=r["sha256"]:
            raise ValueError(f"wrong original pixels {r['ImageID']}")
        with Image.open(p) as im:
            ph,dh=image_fingerprints(im)
        return r["ImageID"],r["sha256"],ph,dh,p

    def add(i,h,ph,dh,p,split):
        j=len(index)
        phash[j],dhash[j]=ph,dh
        index.append((i,split))
        byte_keys[h]=i
        path_by_id[i]=p

    with ThreadPoolExecutor(max_workers=12) as pool:
        for i,h,ph,dh,p in pool.map(old_hash,old):
            add(i,h,ph,dh,p,"exploration")
    for split in sources:
        groups[split],receipt[split]=metadata(*sources[split],old_ids,mids,roots)
    dump(out/"metadata.json",receipt)
    target={"test":LOCK["holdout"]["evaluation_n"],"validation":LOCK["holdout"]["fitting_n"]}
    if smoke:
        for split in groups:
            ranked=sorted((stable(k),k) for k in groups[split])[:16]
            groups[split]={k:groups[split][k] for _,k in ranked}
            target[split]=16
    attempts=0
    close=[]
    accepted={}
    for split in groups:
        quotas=allocate(groups[split],target[split])
        curs=Counter()
        used=Counter()
        records=[]
        failures=[]
        while attempts<cap and time.perf_counter()-start<LOCK["stop"]["media_wall_seconds"]:
            work=[]
            for layer in sorted(quotas):
                missing=quotas[layer]-used[layer]
                remaining=cap-attempts-len(work)
                selected=groups[split][layer][curs[layer]:curs[layer]+min(remaining,missing)]
                curs[layer]+=len(selected)
                work.extend(dict(r,stratum=layer) for r in selected)
            if not work:
                break
            with ThreadPoolExecutor(max_workers=48) as pool:
                for r in pool.map(lambda item:download(out,split,item),work):
                    iid=r["id"]
                    attempts+=1
                    if r["status"]!="downloaded":
                        failures.append(r)
                        continue
                    location=out/split/f"{iid}.jpg"
                    if iid in path_by_id or r["sha256"] in byte_keys:
                        r.update(status="duplicate_id_or_bytes",matches=[iid if iid in path_by_id else byte_keys[r["sha256"]]])
                        failures.append(r)
                        continue
                    n=len(index)
                    d1=np.bitwise_count(phash[:n]^np.uint64(r["phash"]))
                    possible=np.flatnonzero(d1<=6)
                    d2=np.bitwise_count(dhash[possible]^np.uint64(r["dhash"]))
                    matches=sorted((int(d1[a]),int(b),index[a][0],index[a][1]) for a,b in zip(possible,d2) if b<=10)
                    if matches:
                        r.update(status="near_duplicate",matches=matches[:8],match_count=len(matches))
                        close.append((iid,split,location,*matches[0]))
                        failures.append(r)
                        continue
                    add(iid,r["sha256"],r["phash"],r["dhash"],location,split)
                    used[r["stratum"]]+=1
                    records.append(dict(r,status="verified_unscored"))
            dump(out/f"{split}-checkpoint.json",dict(n=len(records),attempts=attempts,records=records,failures=failures))
            print(f"holdout {split}: {len(records)}/{target[split]} accepted; {len(failures)} rejected; {time.perf_counter()-start:.1f}s",flush=True)
        accepted[split]=records
        dump(out/f"{split}-failures.json",failures)
        receipt[split].update(target=target[split],verified_unscored=len(records),score_inference_runs=0,
                              exact_unique_sha256=len({r["sha256"] for r in records}),
                              metadata_only_count=receipt[split]["eligible"]-len(records)-len(failures),
                              failures=Counter(r["status"] for r in failures),quota=quotas,actual=used,
                              label_pos=sum(r["pos"] for r in records),label_neg=sum(r["neg"] for r in records),
                              full_status="complete" if len(records)==target[split] else "partial")
        with (out/f"{split}-manifest.csv").open("w",encoding="utf8",newline="") as f:
            columns=("id","stratum","status","pos","neg","license","sha256","phash","dhash","bytes","url")
            w=csv.DictWriter(f,fieldnames=columns,extrasaction="ignore",lineterminator="\n")
            w.writeheader();w.writerows(records)
    if set(r["id"] for r in accepted["test"])&set(r["id"] for r in accepted["validation"]):
        raise ArithmeticError("candidate splits overlap")
    review=[]
    for j,(iid,split,path,ph,dh,match,match_split) in enumerate(sorted(close,key=lambda x:stable(x[0]))[:24]):
        canvas=Image.new("RGB",(520,258),"white")
        title=ImageDraw.Draw(canvas)
        title.text((8,5),f"{j+1:02d} {split} {iid}  vs  {match_split} {match}  p={ph} d={dh}",fill="black")
        for x,p in ((7,path),(267,path_by_id[match])):
            with Image.open(p) as im:
                display=ImageOps.contain(ImageOps.exif_transpose(im).convert("RGB"),(250,226))
                canvas.paste(display,(x,25))
        canvas.save(out/f"review-{j+1:02}.png")
        review.append(dict(index=j+1,id=iid,match=match,split=split,match_split=match_split,ph=ph,dh=dh))
    dump(out/"summary.json",dict(receipt,elapsed_seconds=time.perf_counter()-start,prior_fingerprint_count=len(old),
         near_review=review,request_attempted_candidates=attempts,governing_protocol_sha=digest(RUN/"protocol.json")))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("data","assets","out"):
        p.add_argument(f"--{k}",type=Path,required=True)
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    main(a.data,a.assets,a.out,a.smoke)
