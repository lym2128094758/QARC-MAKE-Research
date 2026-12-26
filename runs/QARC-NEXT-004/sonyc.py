"""Check the second public candidate without downloading its audio or disclosing sensor coordinates."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import md5
import json
from pathlib import Path

import yaml

from common import digest,dump
from domain import topology


def run(root,out):
    record=json.loads((root/"sonyc-record").read_bytes())
    files={r["key"]:r for r in record["files"]}
    checks={}
    for name in ("annotations.csv","dcase-ust-taxonomy.yaml"):
        path=root/f"sonyc-{name}"
        raw=path.read_bytes()
        if f"md5:{md5(raw).hexdigest()}"!=files[name]["checksum"]:
            raise ValueError(f"SONYC release checksum mismatch: {name}")
        checks[name]=dict(http=200,bytes=len(raw),sha256=digest(path),publisher_md5=files[name]["checksum"])
    tax=yaml.safe_load((root/"sonyc-dcase-ust-taxonomy.yaml").read_bytes())
    edges={(str(parent),f"{parent}-{child}") for parent,children in tax["fine"].items() for child in children if child!="X"}
    x_codes=[f"{parent}-X" for parent,children in tax["fine"].items() if "X" in children]
    nodes={str(k) for k in tax["coarse"]}|{c for _,c in edges}
    clips,sensors=defaultdict(set),defaultdict(set)
    measures=defaultdict(Counter)
    with (root/"sonyc-annotations.csv").open(encoding="utf8",newline="") as f:
        rows=csv.DictReader(f)
        fine=[c for c in rows.fieldnames if "-" in c.split("_",1)[0] and c.endswith("_presence")]
        for x in rows:
            split=x["split"]
            clips[split].add(x["audio_filename"])
            sensors[split].add(x["sensor_id"])
            vals=[int(x[k]) for k in fine]
            measures[split]["annotation_rows"]+=1
            measures[split]["verified_expert_rows"]+=int(x["annotator_id"]=="0")
            measures[split]["positive_fine_multilabel_rows"]+=sum(v==1 for v in vals)>1
            measures[split]["unknown_fine_cells"]+=sum(v==-1 for v in vals)
    keys=sorted(clips)
    dump(out,dict(doi=record["doi"],version=record["metadata"]["version"],metadata_checks=checks,
                  taxonomy=topology(nodes,edges),uncertain_fine_codes=x_codes,annotation_states="presence -1 unknown, 0 explicit absent, 1 present; X is coarse-present subtype unknown",
                  split_unique_clips={k:len(v) for k,v in clips.items()},split_unique_sensors={k:len(v) for k,v in sensors.items()},
                  split_overlap=[dict(a=a,b=b,clip_overlap=len(clips[a]&clips[b]),sensor_overlap=len(sensors[a]&sensors[b]))
                                 for i,a in enumerate(keys) for b in keys[i+1:]],
                  annotation_rows=measures,audio_release_bytes=sum(r["size"] for r in files.values() if r["key"].endswith("tar.gz")),
                  sample_smoke="metadata only; no verified checkpoint-to-native-label map in this preflight; audio archives not downloaded",
                  user_data_policy="only metadata aggregates shipped"))
    print(f"SONYC-UST exact native taxonomy checked: {len(nodes)} nodes, {len(edges)} edges, {len(x_codes)} uncertainty markers",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--external",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    run(a.external,a.out)
