"""Build the result index and a review-only archive from an explicit file list."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


ROOT = Path(__file__).resolve().parents[1]


def load(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8-sig"))


def cases(path):
    with (ROOT / path).open(encoding="utf-8-sig") as file:
        return [json.loads(line) for line in file]


def write(path, contents):
    with (ROOT / path).open("x", encoding="utf-8", newline="\n") as file:
        file.write(contents)


def patch(git_files):
    chunks = []
    for file in git_files:
        relative = file.relative_to(ROOT.parent).as_posix()
        result = subprocess.run(["git", "-c", "core.quotePath=false", "-c", "core.autocrlf=false",
                                 "diff", "--no-index", "--no-ext-diff", "--", "/dev/null", relative],
                                cwd=ROOT.parent, capture_output=True, check=False)
        if result.returncode != 1 or not result.stdout.startswith(b"diff --git"):
            raise RuntimeError(f"could not build Git diff for {relative}: {result.stderr!r}")
        chunks.append(result.stdout)
    write("new_source_and_reports.patch", b"".join(chunks).decode("utf-8"))


def make_zip(paths):
    target = ROOT / "QARC_MAKE_完整审查包.zip"
    with ZipFile(target, "x", compression=ZIP_DEFLATED, compresslevel=7) as archive:
        for path in paths:
            entry = ZipInfo(path.relative_to(ROOT).as_posix(), date_time=(2026, 12, 25, 0, 0, 0))
            archive.writestr(entry, path.read_bytes(), compress_type=ZIP_DEFLATED, compresslevel=7)
    with ZipFile(target) as archive:
        assert archive.testzip() is None
        assert archive.namelist() == [path.relative_to(ROOT).as_posix() for path in paths]
        for line in archive.read("SHA256SUMS.txt").decode("utf-8").splitlines():
            digest, filename = line.split("  ", 1)
            assert sha256(archive.read(filename)).hexdigest() == digest, filename


def main():
    result = dict(schema=1, validation=load("runs/validation/summary.json"),
                  cases=cases("runs/validation/cases.jsonl"),
                  legacy=load("runs/legacy_verified/legacy_audit.json"),
                  benchmark=load("runs/benchmark/timings.json"),
                  earlier_runs={"initial_smoke": load("runs/smoke/summary.json"),
                                "first_full_validation": load("runs/full/summary.json")})
    assert result["validation"]["failed"] == 0
    assert result["validation"]["cases"] == len(result["cases"])
    write("08_完整测试结果.json", json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n")
    source = sorted([*(ROOT / "qarc_v2").glob("*.py"), *(ROOT / "tests").glob("*.py"),
                     *(ROOT / "examples").glob("*.json"), *ROOT.glob("*.md"),
                     ROOT / "source_provenance.json", ROOT / "requirements.txt",
                     ROOT / "experiment_config.json"])
    patch(source)
    evidence = [ROOT / "08_完整测试结果.json", ROOT / "new_source_and_reports.patch"]
    # Files in this explicit list contain only outputs of the synthetic harnesses.
    for name in ("legacy", "legacy_verified"):
        for file in ("legacy_audit.json", "attached_stdout.json", "attached_stderr.log"):
            evidence.append(ROOT / "runs" / name / file)
    for name in ("smoke", "full", "validation"):
        for file in ("summary.json", "cases.jsonl"):
            evidence.append(ROOT / "runs" / name / file)
    for file in ("validation.log", "full_run.log", "legacy_verified.log", "benchmark.log",
                 "benchmark/timings.json", "cli_smoke.json"):
        evidence.append(ROOT / "runs" / file)
    members = sorted(set(source + evidence))
    write("SHA256SUMS.txt", "".join(f"{sha256(p.read_bytes()).hexdigest()}  {p.relative_to(ROOT).as_posix()}\n"
                                    for p in members))
    make_zip(sorted([*members, ROOT / "SHA256SUMS.txt"]))
    print(f"verified archive with {len(members) + 1} files and {len(result['cases'])} validation cases")


if __name__ == "__main__":
    main()
