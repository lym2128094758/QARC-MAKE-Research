"""Acquire selected validation entries of publisher ZIPs using verified, resumable ranges."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256, file_digest
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import time
from urllib.request import Request, urlopen
import zipfile

CATALOG = {
    "jpg": ("https://s3.amazonaws.com/images.cocodataset.org/zips/val2017.zip",
            "val2017.zip", 815585330, r"val2017/\d{12}\.jpg", 5000),
    "png": ("https://calvin-vision.net/wp-content/uploads/data/cocostuffdataset/stuffthingmaps_trainval2017.zip",
            "stuffthingmaps_trainval2017.zip", 659008564, r"(?:[^/]+/)*val2017/\d{12}\.png", 5000),
    "meta": ("https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip",
             "annotations_trainval2017.zip", 252907541, r"annotations/instances_val2017\.json", 1),
}


def hash_file(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def output_json(path, obj):
    tmp = path.with_suffix(".part")
    tmp.write_bytes((json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+"\n").encode("utf8"))
    tmp.replace(path)


def main(root, kind, workers):
    t0 = time.perf_counter()
    url, name, size, regex, expect = CATALOG[kind]
    dest = root/"source"
    dest.mkdir(parents=True, exist_ok=True)
    files = root/"media"/kind
    files.mkdir(parents=True,exist_ok=True)
    existing = dest/name
    selective = dest/(name+".selected")
    range_dir = dest/(kind+"-ranges")
    range_dir.mkdir(exist_ok=True)
    receipts = []

    def transfer(lo, hi):
        p = range_dir/f"{lo:010d}-{hi:010d}.range"
        info = p.with_suffix(".json")
        if p.is_file() and info.is_file():
            receipt = json.loads(info.read_bytes())
            if (p.stat().st_size == hi-lo and receipt["sha256"] == hash_file(p) and
                    receipt["url"] == url and receipt["interval"] == [lo, hi]):
                return p, receipt
            raise ValueError(f"Previously saved range invalid: {p.name}")
        for attempt in range(1,5):
            try:
                headers = {"Range": f"bytes={lo}-{hi-1}", "User-Agent":"QARC NEXT-007B archive validation"}
                with urlopen(Request(url,headers=headers),timeout=50) as response:
                    got = response.headers.get("Content-Range")
                    if response.status != 206 or got != f"bytes {lo}-{hi-1}/{size}":
                        raise ValueError(f"Unexpected range response {response.status}: {got}")
                    raw = response.read(hi-lo+1)
                    etag = response.headers.get("ETag")
                if len(raw) != hi-lo:
                    raise ValueError(f"Short range {len(raw)}/{hi-lo}")
                tmp = p.with_suffix(".part")
                tmp.write_bytes(raw)
                tmp.replace(p)
                receipt = dict(url=url,interval=[lo,hi],sha256=sha256(raw).hexdigest(),etag=etag,
                               attempts=attempt)
                output_json(info,receipt)
                print(kind,"bytes",lo,hi,"attempt",attempt,flush=True)
                return p,receipt
            except (OSError,ValueError) as exc:
                print(kind,"range failure",lo,hi,attempt,repr(exc),flush=True)
                if attempt == 4:
                    raise
                time.sleep(attempt*2)

    def splice(data):
        with selective.open("r+b") as output:
            for p,receipt in data:
                output.seek(receipt["interval"][0])
                with p.open("rb") as source:
                    shutil.copyfileobj(source,output)
                receipts.append(receipt)

    archive = existing
    if not existing.exists() or existing.stat().st_size != size:
        archive = selective
        with selective.open("wb") as f:
            f.truncate(size)
        start = max(0,size-131072)
        splice([transfer(start,size)])
        with selective.open("rb") as f:
            eocd = zipfile._EndRecData(f)
        if eocd is None:
            raise ValueError("Missing archive central directory")
        cd = eocd[zipfile._ECD_OFFSET]
        cd_end = cd+eocd[zipfile._ECD_SIZE]
        if cd < start:
            splice([transfer(cd,min(start,cd_end))])
        with zipfile.ZipFile(selective) as z:
            indexes = sorted(z.infolist(),key=lambda e:e.header_offset)
            targets = [(entry.header_offset,
                        indexes[i+1].header_offset if i+1<len(indexes) else cd)
                       for i,entry in enumerate(indexes) if re.fullmatch(regex,entry.filename)]
        if len(targets) != expect:
            raise ValueError(f"Unexpected selected archive entries: {len(targets)}; scope={kind}")
        blocks = []
        for lo,hi in targets:
            if blocks and lo-blocks[-1][1] <= 32768:
                blocks[-1][1] = hi
            else:
                blocks.append([lo,hi])
        portions = [(i,min(hi,i+8*1024*1024)) for lo,hi in blocks
                    for i in range(lo,hi,8*1024*1024)]
        print(kind,"archive directory ready;",len(portions),"ranges;",sum(hi-lo for lo,hi in portions),"bytes",flush=True)
        with ThreadPoolExecutor(workers) as pool:
            splice(pool.map(lambda pair:transfer(*pair),portions))

    entries = []
    with zipfile.ZipFile(archive) as z:
        selected = [entry for entry in z.infolist() if re.fullmatch(regex,entry.filename)]
        if len(selected) != expect or len({PurePosixPath(x.filename).name for x in selected}) != expect:
            raise ValueError(f"Unexpected archive population for {kind}: {len(selected)}")
        for info in selected:
            raw = z.read(info)  # file size and CRC are checked by ZipFile
            if len(raw) != info.file_size:
                raise ValueError("Archive size disagrees")
            basename = PurePosixPath(info.filename).name
            p = files/basename
            digest = sha256(raw).hexdigest()
            if p.exists() and hash_file(p) != digest:
                raise ValueError(f"Local extracted asset changed: {p}")
            if not p.exists():
                tmp = p.with_suffix(".part")
                tmp.write_bytes(raw)
                tmp.replace(p)
            entries.append(dict(file=basename,member=info.filename,crc32=f"{info.CRC:08x}",
                                bytes=len(raw),sha256=digest))
    receipt = dict(kind=kind,url=url,origin_size=size,
                   archive_sha256=hash_file(archive) if archive==existing else None,
                   partial_zip=archive==selective, ranges=receipts, members=sorted(entries,key=lambda x:x["file"]),
                   selected=len(entries), elapsed_seconds=time.perf_counter()-t0)
    output_json(root/f"acquisition-{kind}.json",receipt)
    print(kind,len(entries),"validation members with verified CRC and SHA-256",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--kind",choices=tuple(CATALOG),required=True)
    p.add_argument("--workers",type=int,default=6)
    a=p.parse_args()
    main(a.out,a.kind,a.workers)
