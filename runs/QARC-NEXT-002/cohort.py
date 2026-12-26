"""Download the public V4 cohort in pinned rank order and retain image provenance."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import time
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image


IMAGE_URL = "https://open-images-dataset.s3.amazonaws.com/validation/{}.jpg"
MAX_BYTES = 40_000_000


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_json(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def image_info(raw):
    with Image.open(BytesIO(raw)) as image:
        image.load()
        if image.format != "JPEG" or not all(image.size):
            raise ValueError("expected a decodable JPEG")
        return list(image.size)


def download(item, metadata, root, locked):
    iid = item["ImageID"]
    if re.fullmatch("[0-9a-f]{16}", iid) is None:
        raise ValueError("invalid V4 ImageID")
    path = root / "images" / f"{iid}.jpg"
    receipt = root / "image-receipts" / f"{iid}.json"
    if receipt.is_file() and path.is_file():
        saved = json.loads(receipt.read_bytes())
        raw = path.read_bytes()
        if (saved["ImageID"] == iid and sha256(raw).hexdigest() == saved["sha256"]
                and (locked is None or saved["sha256"] == locked["sha256"])):
            return saved
    if receipt.is_file() and not path.exists():
        saved = json.loads(receipt.read_bytes())
        if saved.get("status") == "failed" and locked is None:
            return saved
    license_url = metadata["License"]
    result = dict(ImageID=iid, status="failed", license=license_url, attempts=[])
    license_host = urlsplit(license_url).hostname
    if license_host not in {"creativecommons.org", "www.creativecommons.org"}:
        result["attempts"].append(dict(error="no Creative Commons metadata license"))
        write_json(receipt, result)
        return result
    sources = (("cvdf", IMAGE_URL.format(iid)), ("v4-thumbnail", item["Thumbnail300KURL"]),
               ("v4-original", item["OriginalURL"]))
    if locked is not None:
        sources = tuple(pair for pair in sources if pair == (locked["source"], locked["url"]))
        if len(sources) != 1 or license_url != locked["license"]:
            raise ValueError(f"locked source or license disagrees with public metadata: {iid}")
    for label, url in sources:
        if urlsplit(url).scheme not in {"http", "https"}:
            continue
        for retry in range(2):
            try:
                with urlopen(Request(url, headers={"User-Agent": "QARC Open Images research/1.0"}),
                             timeout=12) as response:
                    raw = response.read(MAX_BYTES + 1)
                    final_url, expected_size = response.geturl(), response.headers.get("Content-Length")
                if len(raw) > MAX_BYTES or (expected_size and len(raw) != int(expected_size)):
                    raise ValueError("image byte count mismatch or exceeds cap")
                dimensions = image_info(raw)
                if label == "cvdf" and max(dimensions) > 1024:
                    raise ValueError("CVDF image exceeds expected long edge")
                digest = sha256(raw).hexdigest()
                if locked is not None and digest != locked["sha256"]:
                    raise ValueError("image bytes differ from locked manifest")
                result.update(status="ok", source=label, url=url, final_url=final_url,
                              sha256=digest, bytes=len(raw), dimensions=dimensions,
                              original_rotation=metadata["Rotation"])
                temp = path.with_suffix(".part")
                temp.write_bytes(raw)
                temp.replace(path)
                write_json(receipt, result)
                return result
            except (OSError, ValueError) as exc:
                error = str(exc)
                result["attempts"].append(dict(source=label, url=url, try_number=retry+1,
                                               error=error, http_status=getattr(exc, "code", None)))
                if isinstance(exc, HTTPError) and exc.code in {400, 401, 403, 404, 410}:
                    break
                if retry == 0:
                    time.sleep(.25)
    write_json(receipt, result)
    return result


def annotation_matrix(root, ids, mids):
    row_index = {iid: i for i, iid in enumerate(ids)}
    col_index = {mid: i for i, mid in enumerate(mids)}
    states = np.full((len(ids), len(mids)), -1, dtype=np.int8)
    conflicts = set()
    for entry in csv_rows(root / "papers/validation-annotations-human-imagelabels-boxable.csv"):
        i, j = row_index.get(entry["ImageID"]), col_index.get(entry["LabelName"])
        if i is None or j is None:
            continue
        value = int(entry["Confidence"])
        if value not in (0, 1):
            raise ValueError("unexpected annotation confidence")
        if states[i, j] >= 0 and states[i, j] != value:
            conflicts.add((i, j))
        states[i, j] = value
    for i, j in conflicts:
        states[i, j] = -1
    np.savez_compressed(root / "labels.npz", ids=np.array(ids), mids=np.array(mids),
                        labels=states, known=states >= 0)
    return dict(positive=int(np.count_nonzero(states == 1)),
                negative=int(np.count_nonzero(states == 0)),
                unknown=int(np.count_nonzero(states == -1)),
                images_with_annotations=int(np.count_nonzero((states >= 0).any(axis=1))),
                images_with_positive=int(np.count_nonzero((states == 1).any(axis=1))),
                conflicting_cells=len(conflicts))


def main(root, only_smoke, workers, manifest):
    for name in ("images", "image-receipts"):
        (root / name).mkdir(exist_ok=True)
    sample = root / "openimages_sample3000"
    quota = {r["stratum"]: int(r["quota"]) for r in csv_rows(sample / "strata_allocation.csv")}
    candidates = csv_rows(sample / "candidate_rankings_41620.csv")
    originals = {r["ImageID"]: r for r in csv_rows(root / "papers/validation-images-with-rotation.full.csv")}
    groups = defaultdict(list)
    for candidate in candidates:
        groups[candidate["stratum"]].append(candidate)
    if sum(quota.values()) != 3000 or len(originals) != 41620:
        raise ValueError("unexpected candidate metadata or total quota")
    locked = {}
    if manifest is not None:
        rows = csv_rows(manifest)
        locked = {r["ImageID"]: r for r in rows}
        if len(rows) != 3000 or len(locked) != 3000 or Counter(r["stratum"] for r in rows) != quota:
            raise ValueError("invalid locked cohort keys or quota")
        by_id = {r["ImageID"]: r for r in candidates}
        if any((r["stratum"], r["candidate_rank"]) !=
               (by_id[iid]["stratum"], by_id[iid]["candidate_rank"]) for iid, r in locked.items()):
            raise ValueError("locked candidate ranks disagree with upstream order")
    if only_smoke:
        initial = [groups[stratum][0] for stratum in sorted(quota)[:16]]
    elif locked:
        initial = [by_id[iid] for iid in locked]
    else:
        initial = [r for s in sorted(quota) for r in groups[s][:quota[s]]]
    accepted, attempts = [], []

    def consume(batch, pool):
        jobs = pool.map(lambda row: download(row, originals[row["ImageID"]], root,
                                             locked.get(row["ImageID"])), batch)
        for row, result in zip(batch, jobs):
            record = dict(result, stratum=row["stratum"], candidate_rank=int(row["candidate_rank"]))
            attempts.append(record)
            if result["status"] == "ok":
                accepted.append(record)
            if len(attempts) % 100 == 0:
                print(f"checked={len(attempts)} accepted={len(accepted)}", flush=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        consume(initial, pool)
        if not only_smoke and not locked:
            cursor = quota.copy()
            while True:
                counts = Counter(r["stratum"] for r in accepted)
                batch = []
                for s in sorted(quota):
                    deficit = quota[s] - counts[s]
                    end = min(cursor[s] + deficit, len(groups[s]))
                    batch.extend(groups[s][cursor[s]:end])
                    cursor[s] = end
                if not batch:
                    break
                consume(batch, pool)
    accepted.sort(key=lambda r: (r["stratum"], r["candidate_rank"]))
    ids = [r["ImageID"] for r in accepted]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate image ID")
    counts = Counter(r["stratum"] for r in accepted)
    result = dict(status="smoke" if only_smoke else "complete" if dict(counts) == quota else "incomplete",
                  rows=len(ids), quota_target=16 if only_smoke else 3000,
                  total_attempted=len(attempts), failed_candidates=len(attempts)-len(ids),
                  successful_sources=dict(Counter(r["source"] for r in accepted)),
                  licenses=dict(Counter(r["license"] for r in accepted)),
                  image_bytes=sum(r["bytes"] for r in accepted),
                  distinct_image_hashes=len({r["sha256"] for r in accepted}))
    prefix = "image-smoke" if only_smoke else "cohort"
    write_json(root / f"{prefix}-attempts.json", attempts)
    write_json(root / f"{prefix}-images.json", accepted)
    if not only_smoke:
        with (root / "papers/class-descriptions-boxable.csv").open(encoding="utf-8-sig", newline="") as stream:
            classes = list(csv.reader(stream))
        mids = [r[0] for r in classes]
        if len(mids) != 601 or len(set(mids)) != len(mids):
            raise ValueError("invalid class vocabulary")
        result["strata"] = {s: [quota[s], counts[s]] for s in sorted(quota)}
        result["labels"] = annotation_matrix(root, ids, mids)
        with (root / "cohort-keys.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(("row", "ImageID", "stratum", "candidate_rank", "sha256", "source", "license"))
            writer.writerows((i, r["ImageID"], r["stratum"], r["candidate_rank"], r["sha256"],
                              r["source"], r["license"]) for i, r in enumerate(accepted))
        (root / "mid-order.txt").write_bytes(("\n".join(mids) + "\n").encode())
    write_json(root / f"{prefix}-summary.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "strata"}, indent=2), flush=True)
    return int((only_smoke and len(ids) != 16) or (not only_smoke and result["status"] != "complete"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--locked-images", type=Path)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    raise SystemExit(main(args.root, args.smoke, args.workers, args.locked_images))
