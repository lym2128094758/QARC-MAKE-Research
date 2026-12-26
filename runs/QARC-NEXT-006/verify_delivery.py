"""Check the released evidence hashes, solver counts and no-test gate."""
import ast
from pathlib import Path
import subprocess

from confirmation_gate import check_config
from guard import MODELS, RUN, checked, digest, read


def main():
    e = RUN/"evidence"
    index = read(e/"artifact-index.json")
    checked(RUN/"protocol.json",index["protocol_sha256"])
    for item,stamp in index["evidence"].items():
        path = checked(e/item,stamp["sha256"])
        if path.stat().st_size != stamp["bytes"]:
            raise ValueError(f"Published bytes differ: {path}")
    for subdir in ("figures","logs"):
        for name,sha in index[subdir].items():
            checked(RUN/subdir/name,sha)
    for path in RUN.glob("*.py"):
        ast.parse(path.read_text(encoding="utf8"),filename=path.name)
    _, gate = check_config(RUN/"confirmation-candidate.json")
    if gate["official_execution_enabled"]:
        raise ValueError("Unexpected confirmation unlock")
    data = read(e/"input-audit.json")
    if [data["identity"][k]["n"] for k in ("validation_fit","old_exploration","official_test")] != [1000,3000,3000]:
        raise ValueError("Wrong released cohorts")
    if data["pairwise_id_and_sha256_intersection"] != 0:
        raise ValueError("Overlap detected")
    independent = read(e/"independent-summary-audit.json")
    for model in MODELS:
        classified = read(e/f"{model}-rehearsal.json")
        inference = read(e/f"{model}-full-inference.json")
        if inference["shape"] != [1000,601] or inference["dtype"] != "float32":
            raise ValueError("Unexpected full fitting shape or dtype")
        if (len(classified["cells"]) != 72 or classified["independent_enumerations"] != 360 or
                classified["problems"] or classified["official_test_score_evaluations"]):
            raise ValueError("Unexpected exploration evidence")
        if independent["models"][model]["interval_fields"] != 240:
            raise ValueError("Incomplete independent summary audit")
    monitored = subprocess.check_output(["git","status","--porcelain","--untracked-files=all"],cwd=RUN,
                                        text=True,encoding="utf8",errors="replace")
    blocked = (".pt",".pth",".ckpt",".safetensors",".npz",".jpg",".jpeg",".wav",".env")
    if any(line.strip().strip('"').lower().endswith(blocked) for line in monitored.splitlines()):
        raise ValueError("Working-tree uploads include unexpected binary assets")
    print(f"Verified {len(index['evidence'])} evidence files; 216 cells; 1080 solver audits; test gate pending")
    print("Evidence index SHA-256:",digest(e/"artifact-index.json"))


if __name__=="__main__":
    main()
