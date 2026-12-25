"""Reproduce the public metadata checks without fetching images or weights."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from urllib.request import urlopen


OPENIMAGES = "https://storage.googleapis.com/openimages/"
ASSETS = {
    "bbox_labels_600_hierarchy.json": OPENIMAGES + "2018_04/bbox_labels_600_hierarchy.json",
    "class-descriptions-boxable.csv": OPENIMAGES + "2018_04/class-descriptions-boxable.csv",
    "validation-images-with-rotation.full.csv": OPENIMAGES + "2018_04/validation/validation-images-with-rotation.csv",
    "annotations-v4.csv": OPENIMAGES + "2018_04/validation/validation-annotations-human-imagelabels-boxable.csv",
    "annotations-v5.csv": OPENIMAGES + "v5/validation-annotations-human-imagelabels-boxable.csv",
    "inat2021-val.tar.gz": "https://ml-inat-competition-datasets.s3.amazonaws.com/2021/val.json.tar.gz",
}


def fetch(root, name, url):
    path = root / name
    if not path.exists():
        with urlopen(url, timeout=45) as response:
            body = response.read(25_000_001)
        if len(body) > 25_000_000:
            raise ValueError(f"metadata exceeds size cap: {name}")
        with path.open("xb") as stream:
            stream.write(body)
    data = path.read_bytes()
    return dict(url=url, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def naturalist(path):
    with path.open("rb") as f:
        md5 = hashlib.file_digest(f, "md5").hexdigest()
    if md5 != "4d761e0f6a86cc63e8f7afc91f6a8f0b":
        raise ValueError("iNaturalist archive does not match publisher MD5")
    with tarfile.open(path, "r:gz") as archive:
        info = archive.getmember("val.json")
        if not info.isfile() or info.size > 65_000_000:
            raise ValueError("unexpected validation JSON archive member")
        member = archive.extractfile(info)
        data = json.load(member)
    ranks = ("kingdom", "phylum", "class", "order", "family", "genus", "name")
    nodes = set()
    edges = set()
    for category in data["categories"]:
        lineage = tuple(category[key] for key in ranks)
        if any(not value for value in lineage):
            raise ValueError("missing rank in validation taxonomy")
        branch = [lineage[:i] for i in range(1, len(lineage) + 1)]
        nodes.update(branch)
        edges.update(zip(branch, branch[1:]))
    images = {row["id"] for row in data["images"]}
    annotations = Counter(row["image_id"] for row in data["annotations"])
    licenses = dict(Counter(row["license"] for row in data["images"]))
    return dict(publisher_md5=md5, taxonomy_nodes=len(nodes), taxonomy_edges=len(edges),
                rank_counts=dict(Counter(ranks[len(n) - 1] for n in nodes)),
                roots=sum(len(n) == 1 for n in nodes), multiple_parents=0, is_dag=True,
                image_rows=len(data["images"]), distinct_image_ids=len(images),
                annotated_images=len(images & annotations.keys()),
                images_with_multiple_species_annotations=sum(v > 1 for v in annotations.values()),
                license_counts=licenses,
                licenses={row["id"]: row["name"] for row in data["licenses"]})


def sampling_replays(root, source, ref):
    repro = "paper-MAKE-E-L0/repro/scripts/"
    script = "select_sample_3000.py"
    manifest = subprocess.check_output(["git", "-C", str(source), "show",
        ref + ":paper-MAKE-E-L0/audit/round2/Audit-Baseline-SHA256.csv"]).decode("utf-8-sig")
    expected = {Path(row["path"]).name: row["sha256"] for row in csv.DictReader(
        manifest.splitlines()) if row["path"].startswith("work/openimages_sample3000/")}
    results = {}
    for variant in ("v4", "v5"):
        folder = root / ("run-" + variant)
        papers = folder / "papers"
        papers.mkdir(parents=True, exist_ok=False)
        for name in list(ASSETS)[:3]:
            shutil.copyfile(root / name, papers / name)
        shutil.copyfile(root / f"annotations-{variant}.csv",
                        papers / "validation-annotations-human-imagelabels-boxable.csv")
        # Snapshot only the two scripts at the pinned upstream ref. The checkout is read-only.
        for name in (script, "qarc_paths.py"):
            content = subprocess.check_output(["git", "-C", str(source), "show", ref + ":" + repro + name])
            (folder / name).write_bytes(content)
        env = dict(os.environ, QARC_WORK=str(folder), QARC_PAPERS_DIR=str(papers))
        result = subprocess.run([sys.executable, "-B", "-X", "utf8", str(folder / script)],
                                env=env, capture_output=True, text=True, encoding="utf-8")
        rows = {}
        for out in sorted((folder / "openimages_sample3000").glob("*.csv")):
            actual = hashlib.sha256(out.read_bytes()).hexdigest()
            rows[out.name] = dict(bytes=out.stat().st_size, sha256=actual,
                                  expected_sha256=expected.get(out.name), matches_frozen=actual == expected.get(out.name))
        results[variant] = dict(returncode=result.returncode,
                                stdout=[line for line in result.stdout.splitlines() if not line.startswith("saved ")],
                                stderr=result.stderr.replace(str(folder), "<scratch>"),
                                outputs=rows)
    return results


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--scratch", type=Path, required=True, help="output and metadata cache outside the repository")
    cli.add_argument("--upstream", type=Path, required=True)
    cli.add_argument("--ref", required=True)
    cli.add_argument("--out", type=Path, required=True)
    opts = cli.parse_args()
    opts.scratch.mkdir(parents=True, exist_ok=True)
    assets = {name: fetch(opts.scratch, name, url) for name, url in ASSETS.items()}
    payload = dict(upstream_ref=opts.ref, sources=assets,
                   sampling=sampling_replays(opts.scratch, opts.upstream, opts.ref),
                   inaturalist_preflight=naturalist(opts.scratch / "inat2021-val.tar.gz"))
    with opts.out.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, indent=2)
        stream.write("\n")
    print(json.dumps({"sampling": payload["sampling"], "iNaturalist": payload["inaturalist_preflight"]},
                     indent=2))


if __name__ == "__main__":
    main()
