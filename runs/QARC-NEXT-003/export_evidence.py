"""Export compact public keys, case records, and hashes of retained experiment files."""
import argparse
import csv
import gzip
from io import TextIOWrapper
import json
from pathlib import Path
import platform
import shutil
import sys

import numpy
import scipy

from diagnose import PROTOCOL, RUN, SCALE, digest, dump
from summarize import checked_rows


def top4(out, scratch, mids):
    def node_keys(nodes):
        return " ".join(mids[i] for i in nodes)

    columns = ("model", "family", "ImageID", "query_MID", "tau", "revised_joint_L0", "legacy_joint_L0",
               "revised_singleton_L0", "legacy_singleton_L0", "A_twice_scaled_radius", "revised_edited_MID",
               "legacy_edited_MID", "A_query_free_component", "is_antichain")
    with (out / "top4-results.csv.gz").open("wb") as handle, gzip.GzipFile(
        fileobj=handle, filename="", mode="wb", mtime=0
    ) as compressed, TextIOWrapper(compressed, encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(columns)
        count = 0
        for name in ("full", "siglip-checks"):
            for r in checked_rows(scratch / name):
                if r["k"] != 4 or r["family"] not in {"top", "fixed_vit"}:
                    continue
                def value(v):
                    return "infeasible" if v is None else str(v)
                writer.writerow((r["model"], r["family"], r["id"], node_keys(r["q"]),
                                 PROTOCOL["budgets"]["tau"][r["t"]], value(r["l0"]), value(r["legacy"]),
                                 " ".join(map(value, r["single"])), " ".join(map(value, r["legacy_single"])),
                                 value(r["a2"]), node_keys(r["edits"]), node_keys(r["legacy_edits"]),
                                 int(r["a_no_query_component"]), int(r["antichain"])))
                count += 1
    if count != 36000:
        raise ValueError(f"expected 36,000 top-4 rows, found {count}")
    return count


def repair_cases(out, scratch, mids):
    examples = {}
    for r in checked_rows(scratch / "repair-full"):
        key = (r["model"], r["t"])
        if r["l0"] is None:
            example = "infeasible"
        elif r["projection"].get("edits") is not None and len(r["projection"]["edits"]) > r["l0"]:
            example = "L1_edits_exceed_L0"
        elif r["withdrawal"] is not None:
            example = "M5_event"
        else:
            continue
        group = "/".join(map(str, (*key, example)))
        if group in examples:
            continue
        if r["withdrawal"] is not None:
            for delta in ("0", "1"):
                repeats = r["withdrawal"][delta]["random"]
                r["withdrawal"][delta]["random"] = {"first_draw": repeats[0], "draws": len(repeats),
                    "feasible": sum(x["status"] == "feasible" for x in repeats)}
        examples[group] = dict(r, query_mid=[mids[v] for v in r["q"]])
    dump(out / "repair-cases.json", examples)


def main(scratch, out):
    out.mkdir(parents=True, exist_ok=True)
    receipts = {
        f"{folder}/{name}": f"{folder}-{name}" for folder, names in {
            "smoke": ("inputs.json", "independent-audit.json", "runtime.json"),
            "full": ("inputs.json", "independent-audit.json", "runtime.json"),
            "siglip-checks": ("inputs.json", "independent-audit.json", "runtime.json"),
            "repair-smoke": ("audit.json", "runtime.json"),
            "repair-full": ("audit.json", "runtime.json"),
            "siglip-smoke": ("summary.json", "rows.csv"),
            "siglip-full": ("summary.json", "rows.csv"),
        }.items() for name in names
    }
    for name, target in receipts.items():
        shutil.copyfile(scratch / name, out / target)
    mids = (RUN.parent / "QARC-NEXT-002/evidence/mid-order.txt").read_text(encoding="utf8").splitlines()
    rows = top4(out, scratch, mids)
    repair_cases(out, scratch, mids)
    files = {}
    for folder in ("smoke", "full", "siglip-checks", "repair-smoke", "repair-full"):
        runtime = json.loads((scratch / folder / "runtime.json").read_bytes())
        files[folder] = dict(checkpoints=len(runtime["batches"]),
                             compressed_bytes=sum(r["bytes"] for r in runtime["batches"]),
                             full_receipt=f"{folder}-runtime.json")
    dump(out / "artifact-index.json", dict(
        data_root=str(scratch), protocol_sha256=digest(RUN / "protocol.json"), lattice_scale=SCALE,
        raw_checkpoint_groups=files, model_score_artifacts={mode: dict(file=f"siglip-{mode}/scores.npz",
            bytes=(scratch / f"siglip-{mode}/scores.npz").stat().st_size,
            sha256=digest(scratch / f"siglip-{mode}/scores.npz")) for mode in ("smoke", "full")},
        top4_csv_rows=rows, top4_csv_sha256=digest(out / "top4-results.csv.gz"),
        python=sys.version, platform=platform.platform(), numpy=numpy.__version__, scipy=scipy.__version__,
        scripts_sha256={p.name: digest(p) for p in sorted(RUN.glob("*.py"))}))
    print(f"Exported {rows:,} compact top-4 results and five checkpoint manifests")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--scratch", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    main(args.scratch, args.out)
