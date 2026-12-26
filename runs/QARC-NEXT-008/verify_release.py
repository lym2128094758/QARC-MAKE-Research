"""Cross-check released summaries against real row records, with no image or score access."""
from collections import Counter
import subprocess

import numpy as np

from protocol import RUN,check,digest,read,rows


def require(ok,message):
    if not ok:
        raise ValueError(message)


def m5(e,kind):
    summary=read(e/f"{kind}-m5-summary.json")
    all_ids=set(summary["event_ids"])
    for budget in (0,1):
        records=list(rows(e/f"{kind}-m5-delta{budget}.jsonl.gz"))
        require(len(records)==len(all_ids)==summary["n"] and {r["id"] for r in records}==all_ids,
                "M5 archive identity drift")
        details=summary["budget"][str(budget)]
        for method,stats in details["policy"].items():
            values=[]
            for r in records:
                p=r["policies"][method]
                candidates=p if method=="random" else [p]
                require(len(candidates)==(50 if method=="random" else 1),"Wrong random policy count")
                for v in candidates:
                    if v is not None:
                        require(set(v["edits"]).isdisjoint(v["removed"]) and len(v["edits"])<=budget
                                and len(v["displayed"])+len(v["removed"])==4,
                                "Policy witness role accounting failed")
                        values.append(len(v["removed"]))
            require(len(values)==stats["feasible"] and dict(Counter(map(str,values)))==stats["withdrawals"]["histogram"],
                    "Raw M5 withdrawal distribution differs")
        require(sum(r["independent"]["role_assignments"] for r in records)==details["verified"]["role_assignments"],
                "Independently audited assignment count differs")
    baseline=list(rows(e/f"{kind}-repair-baselines.jsonl.gz"))
    expect=3000 if kind=="old" else 3998
    require(len(baseline)==len({r["id"] for r in baseline})==expect,"Repair denominator mismatch")
    for method in ("greedy","confidence_order"):
        gaps=Counter(len(r[method]["edits"])-r["l0"] for r in baseline if r["l0"] is not None)
        expected=summary["joint_repair"][method]
        require(dict(gaps)=={int(k):v for k,v in expected["histogram"].items()},"Repair histogram mismatch")
    print(kind,summary["n"],"events; both withdrawal contracts and repair rows recomputed",flush=True)


def jpeg(e):
    summary=read(e/"m6-summary.json")
    clean={r["id"]:r for r in rows(e/"m6-q0-fixed_clean.jsonl.gz")}
    ids=sorted(clean)
    expected=set(ids)
    require(len(ids)==3998,"Clean image cohort mismatch")
    fresh=np.random.default_rng(20261227).integers(0,len(ids),size=(2000,len(ids)),dtype=np.int32)
    weight=np.stack([np.bincount(choices,minlength=len(ids)) for choices in fresh]).astype(np.float32)

    def state(row):
        if row["status"]!="evaluated":
            return "U"
        if any(v is None or v>1 for v in row["single"]):
            return "outside"
        if row["l0"] is None or row["l0"]>1:
            return "K"
        return "D"

    for r in summary["cells"]:
        fn=f"m6-q{r['quality']}-{r['track']}.jsonl.gz"
        group={x["id"]:x for x in rows(check(e/fn,summary["row_hashes"][fn[3:]]))}
        require(set(group)==expected,"JPEG cohort drift")
        marginal=Counter(state(g) for g in group.values())
        require((sum(v for k,v in marginal.items() if k!="U"),marginal["D"]+marginal["K"],marginal["K"])==
                (r["N"],r["D"],r["K"]),"Independent JPEG N/D/K differ")
        pair=[(state(clean[i]),state(group[i])) for i in ids]
        indicators=np.array([(a in {"K","D"} and b in {"K","D"},int(b=="K")-int(a=="K"))
                            for a,b in pair],dtype=np.float32)
        indicators[:,1]*=indicators[:,0]
        den,numer=(weight@indicators).T
        rates=np.divide(numer,den,dtype=float,out=np.full(len(den),np.nan),where=den!=0)
        valid=rates[np.isfinite(rates)]
        independently=np.percentile(valid,[2.5,97.5]) if len(valid) else None
        p=r["paired_vs_clean"]
        expected_ci=p["difference_common_D"]["ci95"]
        require(len(valid)==p["difference_common_D"]["defined_draws"] and
                (expected_ci is None if independently is None else np.allclose(independently,expected_ci,rtol=0,atol=1e-12)),
                "Independent common-D CI mismatch")
        in_d={"K","D"}
        transitions=Counter((a,b) for a,b in pair)
        require({"00":transitions["D","D"],"01":transitions["D","K"],"10":transitions["K","D"],
                 "11":transitions["K","K"]}==p["common_transitions"],"Paired event transitions differ")
        require(sum(transitions[a,b] for a in in_d for b in in_d)==p["common_D"],"Common support differed")
        require(sum(transitions["outside",b] for b in in_d)==p["new_D_enter"] and
                sum(transitions[a,"outside"] for a in in_d)==p["old_D_exit"],"Paired support transition differed")
    audit=read(e/"m6-audits.json")
    require(not audit["discrepancies"] and len(audit["verified"])==summary["independent_audits"],
            "Reference audit receipts mismatch")
    print(len(summary["cells"]),"JPEG cells with independent common-D interval and row counts checked",flush=True)


def main():
    e=RUN/"evidence"
    index=read(e/"artifact-index.json")
    source=read(check(RUN/"protocol.json",index["protocol_sha256"]))
    for p,h in source["code_sha256"].items():
        check(RUN/p,h)
    for p,h in source["prior_executor_sha256"].items():
        check(RUN.parent/p,h)
    for name,item in index["artifacts"].items():
        f=check(RUN/name,item["sha256"])
        require(f.stat().st_size==item["bytes"],f"Incorrect released byte count {name}")
    for kind in ("old","coco"):
        m5(e,kind)
    jpeg(e)
    formal=read(e/"formal-handoff.json")
    require(formal["inside_D"]=={"0":2218,"1":415,"2":98,"3":19,"4":1},"Static formal handoff mismatch")
    f=subprocess.check_output(["git","diff","--name-only",source["primary_freeze"],"--","runs/QARC-NEXT-007"],
                              cwd=RUN,text=True).strip()
    require(not f,"Frozen formal run changed")
    print("Verified",len(index["artifacts"]),"artifact SHA-256; formal holdout files unchanged",flush=True)


if __name__=="__main__":
    main()
