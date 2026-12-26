"""M5 withdrawal with exact policy search and a separate direct-edge oracle."""
from collections import Counter
from hashlib import sha256
from itertools import combinations
import time

import numpy as np

from protocol import RANDOM_SEED

STRATEGIES=("exact","lowest","violation","random")
SCALE=25*(1<<40)
EPS,TAU=SCALE//10,SCALE//5


def evaluate_case(graph,state,query,iid,dataset,fit_budget):
    # This implementation reuses the earlier audited fastest per-subset routine
    # but independently verifies minimum withdrawal and both tie objectives.
    from repair import best_for_removed

    stable=tuple(sorted(query,key=lambda i:graph.mids[i]))
    order_low=tuple(sorted(stable,key=lambda i:(state.s[i],graph.mids[i])))
    incident={v:max((int(gap) for a,b,gap in zip(state.p,state.c,state.gap) if v in (a,b)),
                    default=0) for v in stable}
    order_high=tuple(sorted(stable,key=lambda v:(-incident[v],state.s[v],graph.mids[v])))
    seed=int.from_bytes(sha256(f"{RANDOM_SEED}:{dataset}:{iid}:M5".encode()).digest()[:8],"big")
    generator=np.random.default_rng(seed)
    random_orders=[tuple(map(int,generator.permutation(stable))) for _ in range(50)]
    withdrawals=[r for n in range(5) for r in combinations(stable,n)]
    s=state.s
    edges=[(int(a),int(b)) for a,b in zip(graph.ep,graph.ec,strict=True)]
    ranks={int(v):rank for rank,v in enumerate(graph.reference.order)}
    forward=sorted(edges,key=lambda e:ranks[e[0]])
    backward=sorted(edges,key=lambda e:-ranks[e[1]])

    def winner_key(r):
        return (len(r["removed"]),len(r["edits"]),r["disp"],
                tuple(sorted(graph.mids[i] for i in r["removed"])),tuple(sorted(graph.mids[i] for i in r["edits"])))

    store={}
    for r in withdrawals:
        store[r]=best_for_removed(state,stable,r,TAU,fit_budget)
    feasible=[k for k,v in store.items() if v is not None]
    exact=min((store[k] for k in feasible),key=winner_key,default=None)

    def prefix(order):
        for n in range(len(order)+1):
            key=tuple(sorted(order[:n],key=lambda i:graph.mids[i]))
            if store[key] is not None:
                return store[key]
        return None

    def valid(witness,r,e,display):
        remain=sorted(set(stable)-set(r))
        if witness is None or display!=witness[remain].tolist() or any(witness[b]-witness[a]>EPS for a,b in edges):
            return False
        if np.any((witness<0)|(witness>SCALE)):
            return False
        if set(np.flatnonzero(witness!=s))&set(remain)!=set(e):
            return False
        bg=sorted(set(range(len(s)))-set(remain))
        return bool(np.all(abs(witness[bg]-s[bg])<=TAU))

    # Independent direct-edge lower and upper propagation in arrays, all R
    # and 0/1 retained release sets. The projected release is fixed exactly.
    choices=[(r,v) for r in withdrawals
             for v in ((None,*[v for v in stable if v not in r]) if fit_budget else (None,))]
    low=np.tile(np.maximum(0,s-TAU),(len(choices),1))
    high=np.tile(np.minimum(SCALE,s+TAU),(len(choices),1))
    for j,(r,v) in enumerate(choices):
        fixed=[q for q in stable if q not in r and q!=v]
        low[j,fixed]=high[j,fixed]=s[fixed]
        if v is not None:
            low[j,v],high[j,v]=0,SCALE
    for a,b in backward:
        np.maximum(low[:,a],low[:,b]-EPS,out=low[:,a])
    for a,b in forward:
        np.minimum(high[:,b],high[:,a]+EPS,out=high[:,b])
    ok=np.all(low<=high,axis=1)
    candidates={}
    for j,(r,v) in enumerate(choices):
        if not ok[j]:
            continue
        remain=sorted(set(stable)-set(r))
        shown={q:int(s[q]) for q in remain}
        if v is not None:
            shown[v]=int(np.clip(s[v],low[j,v],high[j,v]))
        edits=[q for q in remain if shown[q]!=s[q]]
        raw=dict(removed=list(r),edits=edits,disp=sum(abs(w-s[q]) for q,w in shown.items()),
                 displayed=list(shown.values()))
        if r not in candidates or winner_key(raw)<winner_key(candidates[r]):
            candidates[r]=raw
    for r in withdrawals:
        got=store[r]
        candidate=candidates.get(r)
        if (got is None)!=(candidate is None) or (got is not None and (
                winner_key(got)!=winner_key(candidate) or got["displayed"]!=candidate["displayed"])):
            raise ArithmeticError(f"Independent M5 enumeration mismatch {iid}, R={r}, delta={fit_budget}")
    # Both policy and auditor independently select the optimum, then recover a
    # full witness for every distinct feasible withdrawal set.
    reference=min(candidates.values(),key=winner_key,default=None)
    if (exact is None)!=(reference is None) or (exact is not None and winner_key(exact)!=winner_key(reference)):
        raise ArithmeticError(f"M5 tie mismatch {iid}")
    for r in feasible:
        got=store[r]
        remain=sorted(set(stable)-set(r))
        lo,hi=state.bounds(stable,got["edits"],TAU,withdrawn=r)
        lo[remain]=hi[remain]=got["displayed"]
        w=graph.witness(lo,hi)
        if not valid(w,r,got["edits"],got["displayed"]):
            raise ArithmeticError(f"Full M5 witness failed {iid}, {r}, delta={fit_budget}")
        if got is exact:
            got["full_witness_grid"]=w.tolist()
    return dict(
        policies=dict(exact=exact,lowest=prefix(order_low),violation=prefix(order_high),
                      random=[prefix(order) for order in random_orders]),
        independent=dict(withdrawal_subsets=len(withdrawals),role_assignments=len(choices),
                         feasible_withdrawal_subsets=len(candidates),checked_full_witnesses=len(feasible)),
        order=dict(lowest=order_low,violation=order_high),random_seed=seed,random_orders=random_orders)


def distribution(vals):
    histogram=Counter(str(v) for v in vals)
    return dict(histogram=dict(histogram),mean=float(np.mean(vals)) if vals else None)


def metrics(records):
    """Summarize separately by method; a random row contributes weight one."""
    n=len(records)
    result={}
    for method in STRATEGIES:
        raw=[r["policies"][method] if method=="random" else [r["policies"][method]] for r in records]
        all_candidates=[z for policy in raw for z in policy]
        feasible=[z for z in all_candidates if z is not None]
        per_image=[]
        for group in raw:
            x=[v for v in group if v is not None]
            per_image.append(np.mean([len(z["removed"]) for z in x]) if x else np.nan)
        values=dict(
            feasible=len(feasible),attempted=len(all_candidates),feasible_images=int(np.count_nonzero(np.isfinite(per_image))),
            feasibility_rate=len(feasible)/len(all_candidates),
            withdrawals=distribution([len(z["removed"]) for z in feasible]),
            retained=distribution([4-len(z["removed"]) for z in feasible]),
            retained_edits=distribution([len(z["edits"]) for z in feasible]),
            displayed_l1=distribution([z["disp"]/SCALE for z in feasible]),
            lower_bound_misses=sum(len(v["removed"])>row["lower_bound"]
                                   for row,policy in zip(records,raw,strict=True) for v in policy if v is not None))
        if method=="random":
            values["withdrawals_mean_of_per_image_feasible_means"]=float(np.nanmean(per_image)) if any(np.isfinite(per_image)) else None
        result[method]=(values,np.array(per_image))
    return result
