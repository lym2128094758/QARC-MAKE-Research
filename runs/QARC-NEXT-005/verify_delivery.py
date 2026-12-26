"""Acceptance checks for the published manifests and measured outcome receipts."""
import argparse
import ast
import json
from pathlib import Path
import re
import sys

from shared import RUN,digest,read_csv
sys.path.insert(0,str(RUN))
from publish import saved_l1,verify_replay
from shared import read_rows


def jo(path):
    return json.loads(path.read_bytes())


def main(scratch,evidence,allow_partial):
    index=jo(evidence/"artifact-index.json")
    if index["protocol_sha256"]!=digest(RUN/"protocol.json"):
        raise ValueError("published protocol digest mismatch")
    for path in RUN.glob("*.py"):
        ast.parse(path.read_text(encoding="utf8"))
        if digest(path)!=index["code"][path.name]:
            raise ValueError(f"published source hash mismatch: {path.name}")
    for folder,files in index["assets"].items():
        for name,values in files.items():
            if digest(scratch/folder/name)!=values["sha256"]:
                raise ValueError(f"published receipt not backed by that retained file: {folder}/{name}")
    scale=jo(evidence/"scale-full-summary.json")
    if scale["failures"] or len(scale["checks"])!=144 or len(saved_l1(scale))!=27:
        raise ValueError("physical affine audit failed")
    for lane in ("fixed","sync"):
        if sum(r["N"] for r in scale["cells"] if r["lane"]==lane)!=27000:
            raise ValueError("incomplete affine lane")
    verify_replay(jo(evidence/"replay-replay.json"),list(read_rows(evidence/"replay-replay-subsets.jsonl.gz")))
    control=jo(evidence/"replay-nonlinear.json")
    aligned=control["comparisons"]["equal_count_tau"]["paired"]
    if (aligned["common_D"],aligned["new_D_enter"],aligned["old_D_exit"])!=(2712,79,79):
        raise ValueError("replay support reconciliation failed")
    holdouts=[read_csv(evidence/f"holdout-full-{mode}-manifest.csv") for mode in ("test","validation")]
    ids=[r["id"] for split in holdouts for r in split]
    audit=jo(evidence/"holdout-full-independent-audit.json")
    if [len(s) for s in holdouts]!=[3000,1000] or len(set(ids))!=4000 or audit["models_run_on_holdout"]!=0 or audit["near_hash_conflicts"]:
        raise ValueError("holdout quality gate failed")
    folder=index["audio_result_folder"]
    audio=jo(evidence/f"{folder}-summary.json")
    fit,analysis=audio["fit"],audio["analysis"]
    if (fit,analysis)!=(100,300) and not allow_partial:
        raise ValueError("development audio target not complete")
    if not jo(evidence/f"{folder}-frontend.json")["passed"] or audio.get("errors"):
        raise ValueError("audio gate or independent enumeration failed")
    if "cells" in audio:
        if len(audio["cells"])!=36 or any(r["N"]!=analysis for r in audio["cells"]):
            raise ValueError("incomplete audio cell denominators")
        fit_rows=jo(evidence/f"{folder}-fit-media.json")["rows"]
        eval_rows=jo(evidence/f"{folder}-analysis-media.json")["rows"]
        for key in ("id","source_pcm_sha256","source_group","uploader_group"):
            if {r[key] for r in fit_rows}&{r[key] for r in eval_rows}:
                raise ValueError(f"audio grouped split collision: {key}")
    for link in re.findall(r"\]\(([^)]+)\)",(RUN/"README.md").read_text(encoding="utf8")):
        if not link.startswith(("https://","http://")) and not (RUN/link).exists():
            raise ValueError(f"missing report artifact {link}")
    print(f"PASS: two 27,000-row affine lanes; 256 replay subsets; 4,000 audited unscored images; {fit} fit and {analysis} analysis audio clips; validated source, links and artifact digests")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--scratch",type=Path,required=True);p.add_argument("--evidence",type=Path,required=True)
    p.add_argument("--allow-partial",action="store_true")
    a=p.parse_args();main(a.scratch,a.evidence,a.allow_partial)
