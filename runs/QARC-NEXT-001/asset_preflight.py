"""Audit authorized QARC assets by frozen hashes and report aggregate evidence only."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import zipfile


PATH_VARS = ("QARC_WORK", "QARC_VAL_DIR", "QARC_PAPERS_DIR", "QARC_MODEL_DIR")
SCORES = {
    "scores601_crossfit_1000.npz": "QARC_BASE_SCORES",
    "scores601_rn50_crossfit_1020.npz": "QARC_RN50_SCORES",
    "m6_jpeg_crossfit.npz": "QARC_JPEG_SCORES",
    "m6_noise_blur_crossfit.npz": "QARC_NOISE_BLUR_SCORES",
}
WEIGHTS = ("ViT-B-32.pt", "RN50.pt")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def hierarchy(path, vocabulary):
    """Use the frozen Subcategory-only parser and retain isolated vocabulary labels."""
    tree = json.loads(path.read_bytes())
    edges = set()
    raw_nodes = set()
    ignored_part_links = 0
    stack = [tree]
    while stack:
        parent = stack.pop()
        p = parent["LabelName"]
        raw_nodes.add(p)
        ignored_part_links += len(parent.get("Part", []))
        for child in parent.get("Subcategory", []):
            c = child["LabelName"]
            if p in vocabulary and c in vocabulary:
                edges.add((p, c))
            stack.append(child)
    parents = defaultdict(set)
    undirected = defaultdict(set)
    children = defaultdict(set)
    for p, c in edges:
        parents[c].add(p)
        children[p].add(c)
        undirected[p].add(c)
        undirected[c].add(p)
    roots = sorted(v for v in vocabulary if not parents[v])
    work = list(roots)
    remaining = {v: len(parents[v]) for v in vocabulary}
    for p in work:
        for c in sorted(children[p]):
            remaining[c] -= 1
            if remaining[c] == 0:
                work.append(c)
    unseen = set(vocabulary)
    sizes = []
    while unseen:
        pending = [unseen.pop()]
        for v in pending:
            neighbors = undirected[v] & unseen
            unseen.difference_update(neighbors)
            pending.extend(neighbors)
        sizes.append(len(pending))
    stats = dict(vocabulary=len(vocabulary), raw_subcategory_nodes=len(raw_nodes), edges=len(edges),
                 roots=len(roots), multiple_parents=sum(len(parents[v]) > 1 for v in vocabulary),
                 max_indegree=max((len(parents[v]) for v in vocabulary), default=0),
                 weak_components=len(sizes), isolated=sum(s == 1 for s in sizes),
                 largest_component=max(sizes, default=0), is_dag=len(work) == len(vocabulary),
                 ignored_part_links=ignored_part_links,
                 vocabulary_nodes_absent_from_subcategory_tree=len(vocabulary - raw_nodes))
    return edges, stats


def image_ids(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return [row["ImageID"] for row in csv.DictReader(stream)]


def annotation_stats(path, ids, vocabulary, selected=None):
    annotated, positive = set(), set()
    counts = Counter()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            counts["rows"] += 1
            if row["ImageID"] in ids and row["LabelName"] in vocabulary:
                counts["in_scope_rows"] += 1
                annotated.add(row["ImageID"])
                if row["Confidence"] == "1":
                    positive.add(row["ImageID"])
    counts.update(annotated_images=len(annotated), positive_images=len(positive))
    if selected is not None:
        counts.update(selected_annotated=len(annotated & selected),
                      selected_positive=len(positive & selected))
    return dict(counts)


def inspect_npz(path, wanted_sha):
    """Read members without pickle. Trusted frozen metadata is handled by the replay adapter."""
    import numpy as np

    result = {"members": []}
    with zipfile.ZipFile(path) as archive:
        result["members"] = sorted(archive.namelist())
        with np.load(path, allow_pickle=False) as data:
            for key in ("scores", "ids", "mids"):
                if key not in data.files:
                    result[key] = "missing"
                    continue
                try:
                    value = data[key]
                except ValueError as exc:
                    if "Object arrays" not in str(exc):
                        raise
                    result[key] = "object-array; requires validated frozen hash before pickle loading"
                    continue
                result[key] = {"shape": list(value.shape), "dtype": str(value.dtype)}
                if key == "scores":
                    result[key]["finite_unit_interval"] = bool(
                        np.isfinite(value).all() and ((0 <= value) & (value <= 1)).all()
                    )
                elif value.ndim == 1:
                    result[key]["unique"] = len(set(value.astype(str)))
    result["frozen_hash_verified"] = digest(path) == wanted_sha
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream", type=Path, required=True, help="read-only CASM Git checkout")
    parser.add_argument("--ref", required=True)
    parser.add_argument("--public-inputs", type=Path, required=True)
    parser.add_argument("--annotation-candidate", type=Path, action="append", default=[])
    parser.add_argument("--sample-dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    receipt_path = "paper-MAKE-E-L0/audit/round2/Audit-Baseline-SHA256.csv"
    raw = subprocess.check_output(["git", "-C", str(args.upstream), "show",
                                   args.ref + ":" + receipt_path]).decode("utf-8-sig")
    rows = [row for row in csv.DictReader(raw.splitlines()) if row["path"].startswith(
        ("work/openimages_sample3000/", "work/papers/")) and not row["path"].lower().endswith(
            (".jpg", ".jpeg", ".png"))]
    work = Path(os.environ["QARC_WORK"]) if os.getenv("QARC_WORK") else None
    val = args.sample_dir or (Path(os.environ["QARC_VAL_DIR"]) if os.getenv("QARC_VAL_DIR")
                              else work / "openimages_sample3000" if work else None)
    papers = (Path(os.environ["QARC_PAPERS_DIR"]) if os.getenv("QARC_PAPERS_DIR")
              else work / "papers" if work else None)
    model = (Path(os.environ["QARC_MODEL_DIR"]) if os.getenv("QARC_MODEL_DIR")
             else work / "models" if work else None)
    records = {}
    for row in rows:
        name = Path(row["path"]).name
        expected = row["sha256"]
        options = []
        if name in SCORES and os.getenv(SCORES[name]):
            options.append(("score_file_override", Path(os.environ[SCORES[name]])))
        if "/papers/" in row["path"]:
            if papers:
                options.append(("configured_papers", papers / name))
            options.append(("official_public", args.public_inputs / name))
            if name == "validation-annotations-human-imagelabels-boxable.csv":
                options.extend(("official_annotation_candidate_" + str(i), p)
                               for i, p in enumerate(args.annotation_candidate, 1))
        elif val:
            options.append(("sample_dir", val / name))
        copies = []
        for origin, path in options:
            if path.is_file():
                got = digest(path)
                rec = dict(source=origin, bytes=path.stat().st_size, sha256=got,
                           byte_identical=got == expected)
                if name in SCORES:
                    rec["npz"] = inspect_npz(path, expected)
                copies.append(rec)
        records[row["path"]] = dict(expected_sha256=expected, size=int(row["size_bytes"]),
                                    status=("hash_verified" if any(item["byte_identical"] for item in copies)
                                            else "hash_mismatch" if copies else "missing"), copies=copies)

    public = args.public_inputs
    with (public / "class-descriptions-boxable.csv").open(encoding="utf-8-sig", newline="") as stream:
        vocab = [mid for mid, _ in csv.reader(stream)]
    if len(vocab) != len(set(vocab)):
        raise ValueError("duplicate class MID")
    _, graph = hierarchy(public / "bbox_labels_600_hierarchy.json", set(vocab))
    full_ids = image_ids(public / "validation-images-with-rotation.full.csv")
    full_id_set = set(full_ids)
    selected_file = val / "selected_3000.csv" if val else None
    selected = image_ids(selected_file) if selected_file and selected_file.is_file() else None
    result = dict(upstream_ref=args.ref, frozen_manifest=receipt_path,
                  environment={key: "set" if os.getenv(key) else "unset" for key in (*PATH_VARS, *SCORES.values())},
                  assets=records,
                  expected_shapes=dict(clean_scores=[3000, 601], jpeg_scores=[5, 3000, 601],
                                       noise_blur_scores=[6, 3000, 601]),
                  model_files={file: bool(model and (model / file).is_file()) for file in WEIGHTS},
                  openimages_graph=graph, validation_rows=len(full_ids),
                  unique_validation_ids=len(full_id_set),
                  frozen_ids=(dict(rows=len(selected), unique=len(set(selected)),
                                   in_full=sum(v in full_id_set for v in selected))
                              if selected is not None else None),
                  public_annotations=[dict(sha256=digest(p), **annotation_stats(
                      p, full_id_set, set(vocab), set(selected) if selected is not None else None))
                      for p in args.annotation_candidate if p.is_file()],
                  counts=dict(Counter(r["status"] for r in records.values())))
    with args.out.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps({"status_counts": result["counts"], "graph": graph,
                      "validation_rows": len(full_ids), "frozen_ids": result["frozen_ids"]}, indent=2))


if __name__ == "__main__":
    main()
