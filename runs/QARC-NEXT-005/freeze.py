"""Write a byte-stable named protocol once, before solving or sampling media."""
import argparse
from datetime import datetime,timezone
from hashlib import sha256
import json
from pathlib import Path
import subprocess

RUN=Path(__file__).resolve().parent


def main(data,old,n4,out):
    p3=RUN.parent/"QARC-NEXT-003"/"evidence"
    p4=RUN.parent/"QARC-NEXT-004"/"evidence"
    refs=json.loads((p4/"artifact-index.json").read_bytes())["assets"]
    test_names=("test-images-with-rotation.csv","test-annotations-human-imagelabels-boxable.csv")
    paths={**{f:out/"input"/f for f in test_names},
           "exploration_ids":RUN.parent/"QARC-NEXT-002/evidence/cohort-keys.csv",
           "hierarchy":data/"papers/bbox_labels_600_hierarchy.json",
           "validation_images":data/"papers/validation-images-with-rotation.full.csv",
           "validation_labels":data/"papers/validation-annotations-human-imagelabels-boxable.csv",
           "previous_protocol":p4.parent/"protocol.json",
           "previous_calibration":p4/"calibration-full-summary.json",
           "previous_boundary":p4/"boundary-full-summary.json",
           "previous_counterexample":p4/"boundary-full-greedy-counterexamples.jsonl.gz",
           "previous_ast_scores":n4/"domain/ast-scores.npz",
           "previous_ast_inference":p4/"domain-inference.json",
           "fsd_metadata":n4/"external/metadata", "fsd_ground":n4/"external/ground",
           "ast_model":n4/"external/ast/model.safetensors",
           "ast_processor":n4/"external/ast/preprocessor_config.json",
           "ast_config":n4/"external/ast/config.json",
           "audio_ontology":n4/"external/ontology", "audio_labels":n4/"external/classindex",
           "fsd_release":n4/"external/fsdrecord"}
    sha={key:sha256(path.read_bytes()).hexdigest() for key,path in paths.items()}
    doc=dict(task="QARC-NEXT-005",scope="exploratory image/audio analysis and unscored holdout preparation",
      locked_utc=datetime.now(timezone.utc).isoformat(),task_commit=subprocess.check_output(
          ["git","-C",str(RUN),"rev-parse","HEAD"],text=True).strip(),
      research_baseline="66a38950bc70a3567608a78ec4bf18d1fd8842ee",
      input_sha256=sha, prior_mapping_hashes=refs["calibration-full"],
      affine=dict(a="1/2",b="1/4",source="crossfit",models=["vit","rn50","siglip"],k=4,
                  fixed_queries="original ViT-clean top4 sorted score descending, MID ascending",
                  epsilon=".10",tau=[".15",".20",".30"],L0_delta=1,L1_delta=[".15",".30"],
                  lanes=["fixed original absolute parameters and domain","synchronized absolute parameters and image domain"],
                  arithmetic="twice NEXT-003 lattice, exact integer physical domains; anchored A radius represented in half-grid units",
                  smoke=16,enumerate_per_model_tau=8,secondary_L1_full_LP_per_cell=3,
                  bootstrap=dict(draws=2000,seed=20261227,cluster="ImageID"),
                  nonlinear_path_examples="up to 2 least SHA-256 ImageID per resolved/persistent/emergent class at original tau=.20 and equal-target-D tau separately"),
      replay=dict(id="58fcde91e7cb4315",model="vit",tau=".15",subsets=256,
                  identity="image, model, tau, ordered MID set; one bundle across two families"),
      holdout=dict(release="Open Images 2018_04 V4",evaluation="official test",fitting="unused official validation",
                   evaluation_n=3000,fitting_n=1000,seed="20261230-holdout-v1",
                   strata="smallest lexicographic in-vocabulary root ancestor of any verified positive; no_positive_label otherwise",
                   allocation="one per nonempty stratum, then Hamilton by remaining capacity; sorted stable SHA within strata",
                   download="CVDF JPEG only; CC BY 2.0 official licensing field; skip unavailable/invalid and replace in same stratum; max 6000 candidate attempts across both splits",
                   dedup="exclude original IDs, exact bytes, or joint pHash64<=6 and dHash64<=10, against original and accepted across both splits; all near flags stay excluded even when ambiguous",
                   review="local contact sheets for up to 24 near rejects in stable ID order; no labels or inference viewed",
                   priority="complete evaluation before fitting; validation-fit disjoint from the old exploration and new evaluation; no scoring"),
      audio=dict(release="FSD50K dev train and val; prior 16 eval clips only for extractor diagnostic",
                 checkpoint="MIT AST f826b80d28226b62986cc218e5cec390b1096902",
                 policy="CC0 environmental or foley metadata only; reject any music/speech signals in approved noun whitelist plus explicit denylist; no full archives",
                 seed="20261231-fsd-dev-v1",eval_n=300,fit_n=100,smoke_n=16,
                 grouping="Freesound clip IDs, source PCM hashes, normalized recording family, disjoint uploader buckets (stronger than grouping by stem); no reuse of prior eval",
                 features="16k mono float32 amplitude; official AST Kaldi compliance, independent direct reference; inspect NumPy fallback, require reference finite all clips and direct max deviation <= 1e-5",
                 maps=["native sigmoid","fit-only pooled raw-logit z-score sigmoid"],
                 query=["own", "fixed native"],k=[1,4,8],tau=[".15",".20",".30"],epsilon=".10",delta=1,
                 graph="192 verified MIDs with only native direct ontology edges; absent outputs and edges excluded",
                 reserve="within uploader-role and manifest order; if insufficient clips retain achieved n", independent_enum_per_cell=3),
      stop=dict(media_wall_seconds=1200,audio_range_http_timeout=25, graphics="none used to select cases",
                rule="stop affected lane on unresolved hash/scale/feature discrepancy, retain failure, continue independent lanes"),
      formal_v2="not authorized by this pilot; candidate holdout never scored")
    target=RUN/"protocol.json"
    raw=(json.dumps(doc,indent=2,ensure_ascii=False)+"\n").encode()
    with target.open("xb") as f: f.write(raw)
    print(f"Frozen protocol SHA256 {sha256(raw).hexdigest()} at {doc['locked_utc']} based on {doc['task_commit']}")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for key in ("data","old","n4","out"): p.add_argument(f"--{key}",required=True,type=Path)
    a=p.parse_args()
    main(a.data,a.old,a.n4,a.out)
