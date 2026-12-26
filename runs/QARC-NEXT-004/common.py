"""Shared input gate and exact solver contract for the new analyses."""
import csv
from fractions import Fraction
import json
from pathlib import Path
import sys
import time

import numpy as np

RUN = Path(__file__).resolve().parent
P3 = RUN.parent / "QARC-NEXT-003"
P2 = RUN.parent / "QARC-NEXT-002"
sys.path.insert(0, str(P3))
from diagnose import SCALE, TAUS, Scores, digest, dump, load, read_rows, save_rows, seed_for
from qarc_v2.exact import solve_a, solve_l0_enum
from qarc_v2.model import Problem
from summarize import event_view, paired, rate

LOCK = json.loads((RUN / "protocol.json").read_bytes())
MODEL_FILE = dict(vit="predictions/vit-full/scores.npz", rn50="predictions/rn50-full/scores.npz")
WEIGHTS = {"vit": "ViT-B/32", "rn50": "RN50"}


def read_csv(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def inputs(data, prev):
    t0 = time.perf_counter()
    sig = prev / "siglip-full/scores.npz"
    graph, ids, packed, labels, receipt = load(data, sig)
    receipt.update(preflight_and_graph_seconds=time.perf_counter()-t0,
                   protocol_sha256=digest(RUN/"protocol.json"))
    h = dict(receipt["inputs"])
    h["siglip"] = h.pop("siglip-full/scores.npz")
    if any(h[k] != value for k, value in LOCK["input_sha256"].items()):
        raise ValueError("protocol input hashes differ")
    corpus = read_csv(P2/"evidence/cohort-keys.csv")
    manifest = {r["ImageID"]:r["sha256"] for r in corpus}
    if len(manifest) != len(corpus) or set(manifest) != set(ids):
        raise ValueError("image ID provenance differs from the locked score axes")
    receipt["image_key_receipt"] = digest(P2/"evidence/cohort-keys.csv")
    receipt["weights"] = {}
    published = json.loads((P2/"evidence/public-source.json").read_bytes())["weights"]
    scores = {}
    for model in LOCK["models"]:
        if model == "siglip":
            path = sig
            details = json.loads((sig.parent/"summary.json").read_bytes())
            weight = prev/"siglip-model/model.safetensors"
            expected = details["weights_sha256"]
            scale, bias = details["logit_scale_exp"], details["logit_bias"]
        else:
            path = data/MODEL_FILE[model]
            details = json.loads((path.parent/"summary.json").read_bytes())
            entry = published[WEIGHTS[model]]
            weight = data/"weights"/entry["file"]
            expected = entry["sha256"]
            scale, bias = details["logit_scale"], 0.0
        verified_weight = digest(weight)
        if verified_weight != expected:
            raise ValueError(f"changed {model} weight")
        with np.load(path, allow_pickle=False) as f:
            record = {k:f[k] for k in ("ids","mids","names","cos","logits","scores","fold_assignment")}
        refold = np.empty_like(record["scores"])
        for fold in details["folds"]:
            mask = record["fold_assignment"] == fold["fold"]
            refold[mask] = 1/(1+np.exp(-(record["cos"][mask]-fold["mu"])/fold["sigma"]))
        if (not np.array_equal(refold, record["scores"]) or
                not np.array_equal(record["cos"]*scale+bias, record["logits"])):
            raise ValueError(f"clean parameter replay failed for {model}")
        receipt["weights"][model] = dict(sha256=verified_weight, bytes=weight.stat().st_size,
                                         exp_logit_scale=scale, logit_bias=bias, reconstruction_error=0.0,
                                         fold_sha256=digest(path.parent/"rows.csv"))
        record["fold_parameters"] = details["folds"]
        scores[model] = record
    return graph, ids, packed, labels, scores, receipt


def lattice(values):
    x = np.asarray(values,dtype=np.float64)
    if not np.all(np.isfinite(x)&(x>=0)&(x<=1)):
        raise ValueError("invalid mapped scores")
    rounded = np.rint(np.ldexp(x,40)).astype(np.int64)*25
    return rounded, float(np.max(np.abs(x-rounded/SCALE)))


def top4(graph, values):
    return np.lexsort((np.broadcast_to(graph.lex,values.shape),-values), axis=1)[:,:4]


def trial(state, iid, i, query, t, tau):
    q = [int(v) for v in query]
    l0, edits = state.l0(q,tau)
    singles = state.singletons(q,tau,False)
    radius, bg = state.a_radius(q)
    if ((radius is not None and radius <= 2*tau) != (l0==0)):
        raise ArithmeticError(f"A and L0 disagree: {iid}, {t}")
    return dict(id=iid, i=i, q=q, t=t, tau_grid=tau, l0=l0, edits=edits, single=singles, a2=radius,
                a_no_query_component=bg, status="evaluated", k=len(q),
                antichain=not any(b in state.g.comparable[a] for a in q for b in q))


def reference(graph, row, vals):
    tau = row["tau_grid"] if "tau_grid" in row else TAUS[row["t"]]
    problem = Problem(graph.reference, [Fraction(int(v),SCALE) for v in vals], row["q"], Fraction(tau,SCALE))
    exact, a = solve_l0_enum(problem), solve_a(problem)
    expected = None if row["a2"] is None else Fraction(row["a2"],2*SCALE)
    if exact.value != row["l0"] or a.value != expected:
        raise ArithmeticError(f"Independent enumeration/A disagrees on {row['id']}, {row['q']}, {row['t']}")
    return problem


def marginal(rows):
    view = event_view(rows)
    view["K_over_N"] = rate(view["K"],view["N"])
    radii = [r["a2"]/(2*SCALE) for r in rows if r["a2"] is not None]
    view["A"] = dict(finite=len(radii), infeasible=len(rows)-len(radii),
                     no_query_component=sum(r["a_no_query_component"] for r in rows),
                     mean=float(np.mean(radii)) if radii else None)
    return view


def paired_draws(indices):
    ids = sorted(set(indices))
    return np.random.default_rng(LOCK["bootstrap"]["seed"]).choice(ids,(2000,len(ids)),replace=True)


def audit_pick(rows, n, salt):
    buckets = {}
    for r in rows:
        state=(r["l0"], all(v is not None for v in r["single"]))
        buckets.setdefault(state,[]).append(r)
    for bucket in buckets.values():
        bucket.sort(key=lambda r:seed_for(20261227,salt,r["id"]),reverse=True)
    acts = []
    while len(acts) < n and any(buckets.values()):
        for state in sorted(buckets,key=str):
            if buckets[state] and len(acts)<n:
                acts.append(buckets[state].pop())
    return acts
