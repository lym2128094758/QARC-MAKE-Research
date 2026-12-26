"""Review the Next-007 contract. With a pending decision, all official scoring is disabled."""
import argparse
from datetime import datetime
from pathlib import Path

from guard import RUN, checked, digest, read

REQUIRED = (
    "primary_purpose", "estimand", "joint_infeasible_policy", "numerical_or_missing_policy",
    "comparison", "primary_effect", "minimum_meaningful_difference_pp", "multiplicity",
    "m5_primary", "m6", "second_domain", "supervised_visual",
)


def check_config(path, execute=False):
    config = read(path)
    candidate = read(RUN / "confirmation-candidate.json")
    if config.get("schema") != candidate["schema"] or config.get("task") != candidate["task"]:
        raise ValueError("Wrong confirmation schema or run ID")
    checked(RUN / "protocol.json", candidate["lock"]["protocol_sha256"])
    if config.get("lock") != candidate["lock"] or config.get("data") != candidate["data"]:
        raise ValueError("Official split, scope or fitting lock changed; register a new protocol")
    if config.get("proposal") != candidate["proposal"]:
        raise ValueError("The signed primary configuration differs from the supplied evaluator")
    if config.get("formal_results") is not None:
        raise ValueError("A preregistration must have null formal results")
    if config.get("status") not in ("pending", "approved"):
        raise ValueError("Invalid author approval status")
    decisions = config.get("decisions", {})
    required = [name for name in REQUIRED if decisions.get(name) in (None, "")]
    if config.get("status") == "pending":
        if config.get("allow_formal_test_predictions") is not False:
            raise ValueError("Pending configuration may not enable official predictions")
        if execute:
            raise ValueError("Formal evaluation is disabled until an author decision is recorded")
        return config, dict(status="pending", official_execution_enabled=False, undecided=required)
    if required or config.get("allow_formal_test_predictions") is not True:
        raise ValueError(f"Missing author decisions or formal authorization: {required}")
    approval = config.get("approval_source")
    approved_time = datetime.fromisoformat(config.get("approval_utc") or "")
    if not isinstance(approval, str) or not approval.strip() or approved_time.utcoffset() is None:
        raise ValueError("A source reference and UTC author decision time are required")
    if decisions["primary_purpose"] != "prevalence_only" or decisions["comparison"] != "none":
        raise ValueError("Register a separate comparison protocol/runner if author selects a comparison")
    exact = {
        "estimand": "fixed_accessible_deduplicated_cohort", "primary_effect": "proportion",
        "joint_infeasible_policy": "inclusive_and_finite_only",
        "numerical_or_missing_policy": "unresolved_report_with_bounds",
    }
    if any(decisions[k] != v for k,v in exact.items()):
        raise ValueError("Chosen estimand, effect or uncertainty differs from implemented evaluator")
    return config, dict(status="approved", official_execution_enabled=bool(execute),
                        configuration_sha256=digest(path), author_decision_source=approval)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=RUN / "confirmation-candidate.json")
    args = p.parse_args()
    _, validation = check_config(args.config)
    print(validation)


if __name__ == "__main__":
    main()
