"""Fit two fixed maps on held-out validation data and independently reconstruct them."""
import argparse
import math
from pathlib import Path
import time

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from guard import MODELS, RUN, checked, digest, dump, manifests, read


def fit_maps(cos, logits, labels):
    if cos.shape != logits.shape or cos.shape != labels.shape or not np.isin(labels, (-1, 0, 1)).all():
        raise ValueError("Fitting axes or ternary labels differ")
    if not np.isfinite(cos).all() or not np.isfinite(logits).all():
        raise ValueError("Fitting inputs must be finite")
    margin = np.asarray(cos, dtype=np.float64)
    center, scale = float(margin.mean()), float(margin.std(ddof=0))
    known = labels != -1
    x, y = logits[known].astype(np.float64), labels[known].astype(np.float64)
    pos, neg = int(y.sum()), int(len(y) - y.sum())
    mu, sd = float(x.mean()), float(x.std(ddof=0))
    if min(pos, neg) < 30 or scale <= 0 or sd <= 0:
        raise ValueError(f"Degenerate fit: labels {pos}/{neg}, scales {scale}/{sd}")
    z = (x - mu) / sd

    def objective(theta):
        a, b = theta
        score = a*z + b
        residual = expit(score) - y
        loss = np.mean(np.logaddexp(0, score) - y*score) + 5e-7*a*a
        jac = np.array([np.mean(residual*z)+1e-6*a, np.mean(residual)])
        return loss, jac

    options = dict(maxiter=200, ftol=1e-14, gtol=1e-9)
    solved = minimize(objective, [1., 0.], method="L-BFGS-B", jac=True,
                      bounds=[(0., None), (None, None)], options=options)
    if not solved.success or not np.isfinite(solved.x).all():
        raise ArithmeticError(f"L-BFGS-B {solved.status}: {solved.message}")
    a, b = map(float, solved.x)
    objective_value, gradient = objective(solved.x)
    residual = max(abs(float(gradient[1])),
                   max(0., -float(gradient[0])) if a == 0 else abs(float(gradient[0])))
    if residual > 1e-6:
        raise ArithmeticError(f"Platt projected gradient too large: {residual}")
    return {
        "standardized": dict(input="cos", axis="all image and MID cells", ddof=0, observed=cos.size,
                             center=center, scale=scale),
        "platt": dict(input="native logits", positive=pos, negative=neg, unknown=int((~known).sum()),
                      ddof=0, center=mu, scale=sd, slope=a, intercept=b, iterations=solved.nit,
                      evaluations=solved.nfev, optimization_status=solved.status,
                      convergence=str(solved.message), mean_penalized_loss=float(objective_value),
                      projected_gradient_max=residual, options=options),
    }


def transform(cos, logits, params):
    standard, platt = params["standardized"], params["platt"]
    cos = cos.astype(np.float64)
    logits = logits.astype(np.float64)
    return {
        "independent_standardized": expit((cos - standard["center"]) / standard["scale"]),
        "independent_platt": expit(platt["slope"] * (logits - platt["center"]) / platt["scale"] +
                                  platt["intercept"]),
        "native": expit(logits),
        "affine": (cos + 1)/2,
    }


def metrics(probability, labels):
    known = labels != -1
    p, y = probability[known], labels[known]
    if not len(y):
        return dict(n=0, positive=0, negative=0, unknown=labels.size,
                    label_cell_coverage=0., brier=None, ece=None, bins=[])
    membership = np.minimum(9, (p*10).astype(int))
    bins = []
    ece = 0.
    for i in range(10):
        sel = membership == i
        n = int(sel.sum())
        avg, observed = (float(p[sel].mean()), float(y[sel].mean())) if n else (None, None)
        if n:
            ece += n/len(y)*abs(avg-observed)
        bins.append(dict(index=i, n=n, mean_prediction=avg, observed_positive_fraction=observed))
    return dict(n=len(y), positive=int(y.sum()), negative=int(len(y)-y.sum()),
                unknown=int((~known).sum()), label_cell_coverage=len(y)/labels.size,
                brier=float(np.mean((p-y)**2)), ece=ece, bins=bins)


def audit_parameters(cos, logits, labels, params, maps):
    def moment(values):
        values = values.ravel()
        mean = math.fsum(map(float, values))/len(values)
        sd = math.sqrt(math.fsum((float(x)-mean)**2 for x in values)/len(values))
        return mean, sd

    known = labels != -1
    results = {}
    for name, values in (("standardized", cos), ("platt", logits[known])):
        mean, scale = moment(values)
        spec = params[name]
        errors = dict(center_abs=abs(spec["center"]-mean), scale_abs=abs(spec["scale"]-scale))
        if max(errors.values()) > 1e-12:
            raise ArithmeticError(f"Independent moment mismatch: {name} {errors}")
        results[name] = errors

    s, p = params["standardized"], params["platt"]
    scores64, logits64 = cos.astype(np.float64), logits.astype(np.float64)
    # Rebuild using NumPy tanh, independent of the production SciPy expit path.
    tanh_sigmoid = lambda x: 0.5 + 0.5 * np.tanh(x / 2)
    reference = {
        "independent_standardized": tanh_sigmoid((scores64-s["center"])/s["scale"]),
        "independent_platt": tanh_sigmoid(p["slope"]*(logits64-p["center"])/p["scale"]+p["intercept"]),
        "native": tanh_sigmoid(logits64), "affine": scores64 / 2 + .5,
    }
    errors = {k: float(np.max(np.abs(v-maps[k]))) for k, v in reference.items()}
    if max(errors.values()) > 1e-12:
        raise ArithmeticError(f"Independent score replay mismatch: {errors}")
    results["mapping_max_abs"] = errors
    return results


def run(assets, out, model):
    start = time.perf_counter()
    protocol = read(RUN / "protocol.json")
    cfg_hash = digest(RUN / "protocol.json")
    checked(out / "protocol.json", cfg_hash)
    _, memberships = manifests(assets, protocol)
    fitted = out / f"{model}-full"
    inference = read(fitted / "summary.json")
    if (inference["protocol_sha256"] != cfg_hash or inference["shape"] != [1000, 601] or
            inference["model"] != model):
        raise ValueError("Wrong model or protocol for calibration")
    locked_label_file = read(out / "input-audit.json")["validation_labels_sha256"]
    with np.load(checked(fitted / "scores.npz", inference["scores_sha256"]), allow_pickle=False) as raw, \
         np.load(checked(out / "labels.npz", locked_label_file), allow_pickle=False) as annotation:
        if (not np.array_equal(raw["ids"], annotation["ids"]) or
                not np.array_equal(raw["mids"], annotation["mids"]) or
                list(raw["ids"]) != sorted(memberships["validation_fit"])):
            raise ValueError("Fitting image/MID axis mismatch")
        cos, logits, y = raw["cos"], raw["logits"], annotation["labels"]
    params = fit_maps(cos, logits, y)
    path = out / f"{model}-parameters.json"
    payload = dict(model=model, protocol_sha256=cfg_hash, score_sha256=inference["scores_sha256"],
                   labels_sha256=locked_label_file, outcome="fit-only", parameters=params)
    serialized = __import__("json").loads(__import__("json").dumps(payload, allow_nan=False))
    restored = serialized["parameters"]
    maps = transform(cos, logits, restored)
    serialized.update(reconstruction=audit_parameters(cos, logits, y, restored, maps),
                      fit_only_metrics={k: metrics(v, y) for k, v in maps.items()},
                      seconds=time.perf_counter()-start)
    dump(path, serialized)
    print(f"{model}: independent reconstruction passed ({digest(path)})", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    args = parser.parse_args()
    run(args.assets, args.out, args.model)
