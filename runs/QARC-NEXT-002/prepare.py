"""Prepare pinned public metadata, sampling script and OpenAI CLIP files."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.request import Request, urlopen


RUN = Path(__file__).resolve().parent
REF = "dfa52ae267cc1b1599f05e4836398f72c62e552c"
CLIP_REF = "d05afc436d78f1c48dc0dbf8e5980a9d471f35f6"
CLIP_URL = "https://github.com/openai/CLIP.git"
WEIGHTS = {
    "ViT-B/32": ("ViT-B-32.pt", "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"),
    "RN50": ("RN50.pt", "afeb0e10f9e5a86da6080e35cf09123aca3b358a0c3e3b6c78a7b63bc04b6762"),
}
V4 = {
    "bbox_labels_600_hierarchy.json": "bbox_labels_600_hierarchy.json",
    "class-descriptions-boxable.csv": "class-descriptions-boxable.csv",
    "validation-images-with-rotation.full.csv": "validation-images-with-rotation.full.csv",
    "annotations-v4.csv": "validation-annotations-human-imagelabels-boxable.csv",
}


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def fetch(url, target, expected, cache=None):
    if not target.exists():
        temp = target.with_suffix(target.suffix + ".download")
        with temp.open("wb") as output:
            if cache is not None and cache.is_file() and digest(cache) == expected:
                with cache.open("rb") as stream:
                    shutil.copyfileobj(stream, output, 2**20)
            else:
                request = Request(url, headers={"User-Agent": "QARC independent public asset reconstruction/1.0"})
                with urlopen(request, timeout=60) as response:
                    shutil.copyfileobj(response, output, 2**20)
        if digest(temp) != expected:
            raise ValueError(f"download digest mismatch {target.name} from {url}")
        temp.replace(target)
    if digest(target) != expected:
        raise ValueError(f"cached digest mismatch {target.name}")
    return dict(file=target.name, url=url, sha256=expected, bytes=target.stat().st_size)


def install_sources(root, upstream, cache):
    origins = json.loads((RUN.parent / "QARC-NEXT-001/evidence/public-metadata.json").read_bytes())["sources"]
    papers, scripts, weights = (root / name for name in ("papers", "pinned-upstream", "weights"))
    for folder in (papers, scripts, weights):
        folder.mkdir(parents=True, exist_ok=True)
    records = {}
    for key, filename in V4.items():
        source = origins[key]
        records[filename] = fetch(source["url"], papers / filename, source["sha256"],
                                  cache / key if cache is not None else None)
    for filename in (V4["annotations-v4.csv"], "validation-images-with-rotation.full.csv"):
        with (papers / filename).open(encoding="utf-8-sig", newline="") as f:
            records[filename]["columns"] = csv.DictReader(f).fieldnames
    script_records = {}
    for name in ("select_sample_3000.py", "qarc_paths.py"):
        remote = f"{REF}:paper-MAKE-E-L0/repro/scripts/{name}"
        raw = subprocess.check_output(["git", "-C", str(upstream), "show", remote])
        if (scripts / name).is_file() and (scripts / name).read_bytes() != raw:
            raise ValueError(f"pinned script differs: {name}")
        (scripts / name).write_bytes(raw)
        script_records[name] = sha256(raw).hexdigest()
    ranking = root / "openimages_sample3000"
    if not all((ranking / file).exists() for file in
               ("strata_allocation.csv", "candidate_rankings_41620.csv", "sample_quota_3000.csv")):
        subprocess.run([sys.executable, "-B", str(scripts / "select_sample_3000.py")],
                       env=dict(os.environ, QARC_WORK=str(root), QARC_PAPERS_DIR=str(papers)), check=True)
    replay = json.loads((RUN.parent / "QARC-NEXT-001/evidence/public-metadata.json").read_bytes())["sampling"]["v4"]
    sampling = {}
    for filename, expected in replay["outputs"].items():
        actual = digest(ranking / filename)
        if actual != expected["sha256"]:
            raise ValueError(f"public V4 candidate ordering changed: {filename}")
        sampling[filename] = dict(sha256=actual, frozen_sha256=expected["expected_sha256"],
                                  matches_frozen=actual == expected["expected_sha256"])
    clip_root = root / "openai-clip"
    if not clip_root.is_dir():
        subprocess.run(["git", "clone", CLIP_URL, str(clip_root)], check=True)
        subprocess.run(["git", "-C", str(clip_root), "checkout", "--detach", CLIP_REF], check=True)
    if subprocess.check_output(["git", "-C", str(clip_root), "rev-parse", "HEAD"], text=True).strip() != CLIP_REF:
        raise ValueError("OpenAI CLIP checkout has unexpected HEAD")

    def acquire(item):
        model, (name, expected) = item
        url = f"https://openaipublic.azureedge.net/clip/models/{expected}/{name}"
        return model, fetch(url, weights / name, expected)

    with ThreadPoolExecutor(2) as pool:
        model_records = dict(pool.map(acquire, WEIGHTS.items()))
    return dict(upstream=REF, sampling_seed=20261217, metadata=records, sampling_scripts=script_records,
                sampling=sampling, official_clip=CLIP_REF, weights=model_records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    summary = install_sources(args.root.resolve(), args.upstream, args.cache)
    with args.out.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")
    print(json.dumps(summary, indent=2))
