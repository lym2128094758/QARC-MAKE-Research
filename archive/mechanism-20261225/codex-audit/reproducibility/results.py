"""Read the deduplicated audit results and reconstruct the original JSON byte for byte."""
import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path


AUDIT = Path(__file__).resolve().parents[1]
MANIFEST = AUDIT / "reports" / "08_完整测试结果.json"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def components():
    manifest = read_json(MANIFEST)
    parts = {}
    for key, entry in manifest["components"].items():
        path = (MANIFEST.parent / entry["path"]).resolve()
        raw = path.read_bytes()
        if entry["format"] == "jsonl.gz":
            raw = gzip.decompress(raw)
        if sha256(raw).hexdigest() != entry["sha256"]:
            # Git for Windows can check out text blobs with CRLF line endings.
            raw = raw.replace(b"\r\n", b"\n")
            if sha256(raw).hexdigest() != entry["sha256"]:
                raise ValueError(f"evidence hash mismatch: {path.name}")
        parts[key] = ([json.loads(line) for line in raw.splitlines()]
                      if entry["format"] == "jsonl.gz" else json.loads(raw))
    result = dict(schema=manifest["original_schema"], validation=parts["validation"],
                  cases=parts["cases"], legacy=parts["legacy"], benchmark=parts["benchmark"],
                  earlier_runs=dict(initial_smoke=parts["initial_smoke"],
                                    first_full_validation=parts["first_full_validation"]))
    data = (json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
    if sha256(data).hexdigest() != manifest["original_sha256"]:
        raise ValueError("reconstructed result digest does not match the local delivery")
    return result, data


def metrics(result):
    rows = result["cases"]
    summary = result["validation"]
    stats = summary["stats"]
    statuses = Counter(row["status"] for row in rows)
    assert len(rows) == summary["cases"] and statuses["fail"] == summary["failed"]
    assert statuses["pass"] + statuses["fail"] == len(rows)
    withdrawn = sum(len(row["result"]["withdrawal"]) for row in rows)
    not_tight = 0
    for row in rows:
        e = row["result"]["l0"]["matching"]["value"]
        for delta, results in row["result"]["withdrawal"].items():
            optimal = results["matching"]["value"]
            if optimal is not None:
                assert optimal >= max(0, e - int(delta))
                not_tight += int(optimal > max(0, e - int(delta)))
    assert withdrawn * 4 == stats["withdrawal_independent_checks"]
    assert len(rows) * 4 == stats["l0_independent_checks"]
    assert not_tight == stats["withdrawal_lower_bound_nontight"]
    assert sum(row["family"] == "exact_grid" for row in rows) == stats["l1_independent_grid"]
    assert sum(2 for row in rows if row["result"]["l1"]["lp"]["status"] == "optimal") == stats["l1_exact_certificates"]
    return dict(cases=len(rows), failures=summary["failed"], withdrawal_budget_cases=withdrawn,
                l0_independent_checks=stats["l0_independent_checks"],
                withdrawal_independent_checks=stats["withdrawal_independent_checks"],
                l1_exact_certificates=stats["l1_exact_certificates"],
                l1_independent_grid=stats["l1_independent_grid"],
                withdrawal_lower_bound_nontight=not_tight)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, help="write the reconstructed original JSON to a new file")
    args = parser.parse_args()
    result, raw = components()
    if args.out:
        with args.out.open("xb") as output:
            output.write(raw)
    print(json.dumps(metrics(result), indent=2))


if __name__ == "__main__":
    main()
