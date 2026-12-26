"""Freeze the official validation data, graph and experiment before analysis scoring."""
import argparse
from datetime import datetime, UTC
import json
from pathlib import Path
import subprocess

from acquire import hash_file

RUN=Path(__file__).resolve().parent


def main(out):
    if (RUN/"protocol.json").exists() or (out/"protocol.json").exists():
        raise FileExistsError("Freeze is write-once")
    evidence=RUN/"evidence"
    cohort=json.loads((evidence/"cohort-summary.json").read_bytes())
    fit=cohort["split"]["fit"]["images"]
    analysis=cohort["split"]["analysis"]["images"]
    graph=json.loads((evidence/"graph.json").read_bytes())
    lock=dict(task="QARC-NEXT-007B",utc=datetime.now(UTC).isoformat(),
              base_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=RUN,text=True).strip(),
              scope="external verification on an independent real visual corpus, fixed accessible COCO validation cohort",
              source_release="COCO-Stuff 164K and COCO 2017 official val, JPEGs plus indexed stuffthingmaps PNG",
              graph_sha256=hash_file(evidence/"graph.json"),edge_sha256=hash_file(evidence/"edges.csv"),
              publisher_edge_audit_sha256=hash_file(evidence/"publisher-edge-audit.json"),
              cohort_sha256=hash_file(evidence/"cohort.jsonl.gz"),
              cohort_summary_sha256=hash_file(evidence/"cohort-summary.json"),
              input_acquisition_sha256=cohort["acquisition_sha256"],
              annotation_aggregates_sha256=cohort["masks_by_image_sha256"],
              graph_sources=graph["source"],dedup_evidence_sha256=hash_file(evidence/"dedup-and-failures.json"),
              counts=dict(fit=fit,analysis=analysis),sample_order="deterministic SHA-256(seed + colon + indexed COCO ImageID)",
              seed=cohort["seed"],
              dedup="IDs, verified media SHA-256, union of exact/near pairs with pHash <=6 AND dHash <=10; any external match excludes group; one representative internally; no group crosses roles",
              labels="PNG uint8 indexed pixel +1 = publisher labels.txt; 255 void; original area/void recorded; absent is not explicit negative; ancestors only inferred for separate coverage",
              model="OpenAI CLIP ViT-B/32 FP32 CUDA no TF32, frozen NEXT-006 prompt and preprocessing, encode each parent and child from its own text",
              optional_replication="OpenAI CLIP RN50 FP32 on exactly the same split and class axis",
              batch=16,decode_workers=3,
              next006_protocol_sha256=hash_file(RUN.parent/"QARC-NEXT-006/protocol.json"),
              archived_precision_compat_sha256=hash_file(RUN.parent/"QARC-NEXT-006/execution-compat.json"),
              calibration="pooled all fit-only cosine image/node cells, float64 population standard deviation, sigmoid((x-mu)/sigma), independent fsum reconstruction",
              sensitivity="native sigmoid of pretrained logits; own ranking and fixed budget units; compare second visual corpus, not strict causal model/dataset effect",
              query="top own mapped score, stable taxonomy IDs break exact ties; both edit semantics use the identical ordered query",
              epsilon=".10",delta_l0=1,primary=dict(k=4,tau=".20",mapping="standardized",model="vit"),
              cells=[dict(k=k,tau=t) for k,t in ((4,".20"),(1,".20"),(8,".20"),(4,".15"),(4,".30"))],
              semantics=dict(new="editable anchors [0,1], fixed anchors equal observation, background clipped tau boxes",
                             old="selected editable anchors keep clipped tau boxes",
                             singletons="other query candidates resume role of background nodes"),
              outcome="D all singleton optima finite and <=1; K joint >1 or infeasible among D; Wilson is descriptive only; report finite-only, K/N, D/N, paired common D and event transitions",
              statistics=dict(bootstrap_seed=20261227,draws=2000,cluster="COCO ImageID after near-duplicate grouping",
                              inference="descriptive/exploratory comparisons, no data-dependent test choices"),
              independent="each image 16 subsets at top4 tau=.20 for both maps and compared semantics, same-arm feasible witness independently checked; expand every unique same-action baseline gap",
              baseline="existing largest-gap local greedy and lowest-score confidence-order, same revised domains and checked recoveries",
              budget_cutoff_precision="exact decimal tolerances on integer grid; require mapped scores finite; flag near either-score quantization boundary, record numerical unresolved",
              stops=["stop affected stage if source SHA, axis, cohorts, model or precision proof differ",
                     "retain per-image and asset errors, zeroes, exact mismatches and infeasible rows",
                     "no test pixels/labels and no formal NEXT-007 inference",
                     "no post-result thresholds, prompt edits or graph reconstruction"],
              source_code_sha256={name:hash_file(RUN/name) for name in
                                  ("acquire.py","cohort.py","hierarchy.py","score.py","solve.py","freeze.py")})
    blob=(json.dumps(lock,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode("utf8")
    for p in (RUN/"protocol.json",out/"protocol.json"):
        with p.open("xb") as f:
            f.write(blob)
    print(f"Frozen: {fit} fitting and {analysis} analysis images, protocol {hash_file(RUN/'protocol.json')}",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    main(p.parse_args().out)
