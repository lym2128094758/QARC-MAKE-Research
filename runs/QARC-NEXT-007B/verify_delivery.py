"""Check signed stage bytes, released case records and retained raw-source provenance."""
import ast
import csv
import gzip
import json
from pathlib import Path
import subprocess
import sys

from acquire import hash_file
from release import verify_results
from score import checked,locked_inputs,read,verify_commit

RUN=Path(__file__).resolve().parent
FREEZE="f25e2a7c96bb585c5b784216cacd3d4404efe1bf"


def main():
    protocol,graph,cohort=locked_inputs()
    verify_commit(FREEZE,protocol)
    evidence=RUN/"evidence"
    published=read(evidence/"artifact-index.json")
    checked(RUN/"protocol.json",published["protocol_sha256"])
    for name,r in published["artifacts"].items():
        p=checked(RUN/name,r["sha256"])
        if p.stat().st_size!=r["bytes"]:
            raise ValueError(f"Published size differs: {name}")
    for name,sha in protocol["source_code_sha256"].items():
        checked(RUN/name,sha)
    for p in RUN.glob("*.py"):
        ast.parse(p.read_text(encoding="utf8"),filename=p.name)
    fitting=[r["id"] for r in cohort if r["role"]=="fit"]
    evaluation=[r["id"] for r in cohort if r["role"]=="analysis"]
    if set(fitting)&set(evaluation) or (len(fitting),len(evaluation))!=(1000,3998):
        raise ValueError("Fitting and analysis release IDs do not reconcile")
    axis={i:r["id"] for i,r in enumerate(graph["nodes"])}
    annotation_count=0
    all_ids=set(fitting)|set(evaluation)
    with gzip.open(evidence/"image-annotation-areas.jsonl.gz","rt",encoding="utf8") as stream:
        for r in map(json.loads,stream):
            annotation_count+=1
            if (r["id"] not in all_ids or
                    sum(r["direct_present_area"].values())+r["void_pixels"]!=r["size"][0]*r["size"][1]):
                raise ValueError("Released segmentation area accounting differs")
    if annotation_count!=len(all_ids):
        raise ValueError("Released segmentation area count differs")
    rows=0
    for m in ("vit","rn50"):
        outcome=read(evidence/f"{m}-mechanism-summary.json")
        raw=checked(evidence/f"{m}-per-image.jsonl.gz",outcome["rows_sha256"])
        rows+=verify_results(raw,outcome,evaluation)
        case=read(evidence/f"{m}-real-counterexamples.json")
        gaps=case["algorithm_gap_cases"]
        gap_index={(c["id"],c["map"],c["tau"],tuple(sorted(c["query"]))) for c in gaps}
        release_main={c["id"]:c for c in case["conditional_hidden_cases"] if c["legacy_K"] and not c["revised_K"]}
        published_flips=set()
        with gzip.open(raw,"rt",encoding="utf8") as stream:
            for r in map(json.loads,stream):
                primary=(r["mapping"],r["k"],r["t"])==("standardized",4,1)
                if primary and r["id"] in release_main:
                    expected=release_main[r["id"]]
                    b=r["legacy"]
                    if (r["l0"],b["l0"])!=(expected["revised_opt"],expected["legacy_opt"]):
                        raise ValueError("Published gap case differs from row")
                    if not (r["l0"]<=1<b["l0"] and all(v in (0,1) for v in r["single"]+b["single"])):
                        raise ValueError("Published semantic flip fails its defining inequality")
                    published_flips.add(r["id"])
                if any((v["gap"] or 0)>0 for v in r.get("baselines",{}).values()):
                    key=(r["id"],r["mapping"],(.15,.20,.30)[r["t"]],
                         tuple(sorted(axis[j] for j in r["q"])))
                    if key not in gap_index:
                        raise ValueError("Undocumented positive baseline gap")
        if published_flips!=set(release_main) or len(gap_index)!=len(gaps):
            raise ValueError("Duplicate or absent released real examples")
        print(m,"joint rows",outcome["outcome_units"]["configured_model_map_query_budget_evaluations"],
              "main legacy-only events",len(published_flips),"unique baseline cases",len(gaps))
    with (evidence/"cells.csv").open(encoding="utf8",newline="") as f:
        if len(list(csv.DictReader(f)))!=40:
            raise ValueError("Wrong CSV cell count")
    tracked=subprocess.check_output(["git","ls-files","runs/QARC-NEXT-007B"],cwd=RUN,text=True).splitlines()
    blocked=(".jpg",".jpeg",".zip",".pt",".safetensors",".npz",".env",".wav")
    if any(path.lower().endswith(blocked) for path in tracked):
        raise ValueError("Source media, model weights or full score matrices staged")
    print(f"Verified {rows} per-image configured outcomes and {annotation_count} area records")


if __name__=="__main__":
    main()
