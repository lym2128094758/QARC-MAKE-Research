"""Check released hashes, raw-event accounting, and audited fixed protocol."""
import csv
import gzip
import json
from pathlib import Path
import subprocess

from audit import RUN, SIGNED, check, read


def main():
    e = RUN/"evidence"
    index = read(e/"artifact-index.json")
    check(RUN/"approved.json",SIGNED)
    if index["configuration_sha256"]!=SIGNED:
        raise ValueError("Release does not use the approved configuration")
    for name,r in index["artifacts"].items():
        p=check(RUN/name,r["sha256"])
        if p.stat().st_size!=r["bytes"]:
            raise ValueError(f"Released artifact size differs: {name}")
    official = read(check(e/"prevalence.json",index["original_prevalence_sha256"]))
    audit = read(e/"independent-audit.json")
    check(e/"per-image.jsonl.gz",official["per_image_sha256"])
    raw_audit=check(e/"per-image-audit.jsonl.gz",audit["per_image_audit_sha256"])
    with gzip.open(raw_audit,"rt",encoding="utf8") as f:
        detail=list(map(json.loads,f))
    with gzip.open(e/"per-image.jsonl.gz","rt",encoding="utf8") as f:
        evaluated=list(map(json.loads,f))
    if (len(detail)!=3000 or len({r["id"] for r in detail})!=3000 or
            [r["id"] for r in detail]!=[r["id"] for r in evaluated]):
        raise ValueError("Published independent and primary image axes differ")
    if sum(r["stable_sha_sample"] for r in detail)!=30:
        raise ValueError("Stable-hash minimum audit sample not verified")
    events = {r["id"] for r in detail if r["main_event"] is True}
    count = official["ratio_summary"]
    if (len(events)!=count["K"] or audit["all_K_checked"]!=len(events) or audit["discrepancies"] or
            sum(r.get("eligible") is True for r in detail)!=count["D"]):
        raise ValueError("Published per-image event counts differ")
    with (e/"table-main.csv").open(encoding="utf8",newline="") as f:
        rows=list(csv.DictReader(f))
    if len(rows)!=4 or [(int(r["numerator"]),int(r["denominator"])) for r in rows] != [
        (count[k]["numerator"],count[k]["denominator"]) for k in ("K_D","D_N","K_N","finite_only")
    ]:
        raise ValueError("Table does not match primary receipt")
    files = subprocess.check_output(["git","ls-files",str(RUN)],text=True,cwd=RUN).splitlines()
    if any(f.lower().endswith((".jpg",".jpeg",".npz",".safetensors",".pt",".env")) for f in files):
        raise ValueError("Source assets are excluded from the release")
    print(f"Verified {len(index['artifacts'])} released artifact hashes and {len(detail)} image rows; {len(events)} events.")


if __name__=="__main__":
    main()
