"""Run the frozen function bodies on isolated synthetic inputs, without loading datasets."""
import argparse
import ast
from contextlib import redirect_stdout
from io import StringIO
import itertools
import json
import subprocess
import sys
import os
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import shortest_path


def load_functions(path, names, **context):
    tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    selected = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                and node.name in names]
    scope = dict(np=np, linprog=linprog, coo_matrix=coo_matrix, itertools=itertools, **context)
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), scope)
    return scope


def legacy(repo, edges, n, eps):
    src = repo / "paper-MAKE-E-L0" / "repro" / "scripts"
    scope = dict(EDGES=edges, N=n, EPS=eps)
    generator = load_functions(src / "step0_confirm.py",
                               {"l0_le1", "feasible", "linf_move", "antichain"}, **scope)
    verifier = load_functions(src / "verify_l0.py", {"l0_le1", "is_feasible"}, **scope)
    return src, generator, verifier


def independent_grid(scores, edges, tau, fixed, released):
    """A separate finite exhaustive reference for tenth-grid audit examples."""
    grid = range(11)
    for z in itertools.product(grid, repeat=len(scores)):
        if any(z[c] - z[p] > eps for p, c, eps in edges):
            continue
        if all(z[i] == x if i in fixed else i in released or abs(z[i] - x) <= tau
               for i, x in enumerate(scores)):
            return z
    return None


def verifier_main(path, functions, evidence, **scope):
    stdout = StringIO()
    main = load_functions(path, set(functions) | {"main"}, os=os, VAL="",
                          json=SimpleNamespace(load=lambda _: evidence),
                          open=lambda *args, **kwargs: None, **scope)["main"]
    with redirect_stdout(stdout):
        main()
    return stdout.getvalue().strip()


def run(repo):
    src, old, check = legacy(repo, [(0, 1), (0, 2), (0, 3)], 4, .1)
    star = np.array([.40, .80, .78, .76])
    q = set(range(4))
    old_star = [old["l0_le1"]({i}, star, .2) for i in q] + [old["l0_le1"](q, star, .2)]
    verify_star = check["l0_le1"](q, star, .2)
    context = SimpleNamespace(SCORES=[star], VAL="", feasible=old["feasible"], l0_le1=old["l0_le1"])
    analyze = load_functions(src / "m4_m5_l0.py", {"analyze"}, sc=context)["analyze"]
    event = analyze(dict(image_index=0, Q=sorted(q), tau=.2))
    event["image_id"] = "synthetic-star"
    star_scope = dict(SCORES=[star], N=4, EDGES=[(0, 1), (0, 2), (0, 3)], EPS=.1)
    l0_functions = {"l0_le1", "is_feasible"}
    accepted_old_star = verifier_main(src / "verify_l0.py", l0_functions,
                                     {"events": [event]}, **star_scope)
    missing_example = dict(event, l0_min_change_sets=[])
    missing_accepted = verifier_main(src / "verify_l0.py", l0_functions,
                                     {"events": [missing_example]}, **star_scope)
    outside = dict(image_id="synthetic-outside", image_index=0, Q=[0], tau=0,
                   l0_min_changed_anchors=0, l0_min_change_sets=[[]],
                   min_withdrawal_count=0, min_withdrawal_example_remaining=[1])
    outside_accepted = verifier_main(src / "verify_l0.py", l0_functions, {"events": [outside]},
                                     SCORES=[np.zeros(2)], N=2, EDGES=[], EPS=0)
    witness = [0.70, 0.80, 0.78, 0.76]
    assert old_star == [1, 1, 1, 1, 2] and verify_star == 2
    assert not old["feasible"]({1, 2, 3}, star, .2)
    assert all("verified 1 / 1" in output
               for output in [accepted_old_star, missing_accepted, outside_accepted])

    _, edge, _ = legacy(repo, [(0, 1)], 2, 0)
    x = np.array([0., 1.])
    release = independent_grid([0, 10], [(0, 1, 0)], 1, set(), {1})
    empty = independent_grid([0, 10], [(0, 1, 0)], 1, set(), set())
    strict = [independent_grid([0, 10], [(0, 1, 0)], 1, retained, set())
              for retained in [{0, 1}, {0}, {1}, set()]]
    edge_old = edge["l0_le1"]({1}, x, .1)
    finite_old_at_boundary = edge["linf_move"]({0, 1}, np.array([0., 1e-9]))
    assert edge_old == 2 and release is not None and empty is None and strict == [None] * 4
    shortest_zero_sparse = float(shortest_path(csr_matrix([[0, 0], [0, 0]]))[0, 1])
    assert np.isinf(shortest_zero_sparse)
    _, disconnected, _ = legacy(repo, [(0, 1), (2, 3)], 4, 0.)
    _, component, _ = legacy(repo, [(0, 1)], 2, 0.)
    a_full = disconnected["linf_move"]({0}, np.array([.5, .5, 0., 1.]))
    a_anchored = component["linf_move"]({0}, np.array([.5, .5]))
    assert a_full == .5 and a_anchored == 0.
    matrix = load_functions(src / "verify_l1_cert.py", {"build_ab_c"}, N=2,
                            EDGES=[(0, 1)], EPS=.1)["build_ab_c"]
    A, b, c = matrix({1}, np.array([.5, .75]), 0.)
    optimum = linprog(c, A_ub=A, b_ub=b, bounds=(None, None), method="highs")
    lam = -optimum.ineqlin.marginals
    lam[4] += 5e-7
    lower = float(-(lam @ b))
    residual = float(np.abs(A.T @ lam + c).max())
    gap = float(abs(lower - optimum.fun))
    accepted = bool(lam.min() >= -1e-12 and residual <= 1e-6 and gap <= 1e-6
                    and lower > .15 + 1e-9)
    event_l1 = dict(image_id="synthetic-l1", image_index=0, Q_names=["child"], tau=0.,
                    e_Q=float(optimum.fun), delta=.15,
                    support=[[i, float(v)] for i, v in enumerate(lam) if v])
    actual_l1 = verifier_main(src / "verify_l1_cert.py", {"build_ab_c"}, [event_l1], N=2,
                              EDGES=[(0, 1)], EPS=.1, SCORES=[np.array([.5, .75])],
                              NAME2I={"child": 1})
    assert accepted and "verified 1 / 1" in actual_l1

    # Old antichain rejection has no exit if the requested k exceeds graph width.
    code = ("import numpy as np\nfrom pathlib import Path\n"
            "from legacy_audit import load_functions\n"
            + f"path=Path({str(src / 'step0_confirm.py')!r})\n"
            "s=load_functions(path, {'antichain'}, N=2, D=np.array([[0,0],[np.inf,0]]))\n"
            "print('entered', flush=True)\ns['antichain'](2, np.random.default_rng(27))\n")
    try:
        subprocess.run([sys.executable, "-B", "-c", code], cwd=Path(__file__).parent,
                       capture_output=True, check=True, timeout=3)
    except subprocess.TimeoutExpired as exc:
        assert b"entered" in exc.stdout
    else:
        raise AssertionError("old antichain sampler unexpectedly terminated")
    return dict(star=dict(old_single_joint=old_star, verifier_joint=verify_star,
                          old_m4=event, corrected_witness=witness, verifier_stdout=accepted_old_star),
                role_and_withdrawal=dict(old_single=edge_old, retained_released_witness=release,
                                         strict_search=strict, fully_withdrawn=empty),
                decomposition=dict(full=a_full, anchors_only=a_anchored, tau=.5),
                forged_l1=dict(lp=float(optimum.fun), alleged_lower=lower, residual=residual,
                               gap=gap, accepted=accepted, verifier_stdout=actual_l1),
                other=dict(old_numeric_boundary_radius=finite_old_at_boundary,
                           required_boundary_status="infeasible", omitted_sparse_zero_edge=True,
                           missing_l0_example_stdout=missing_accepted,
                           outside_query_stdout=outside_accepted,
                           antichain_sampler="timed out after entering impossible request"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--zip", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    result = run(args.repo)
    if args.zip:
        with ZipFile(args.zip) as archive:
            previous = json.loads(archive.read("results.json"))
            command = [sys.executable, "-B", "-c", archive.read("verify.py").decode("utf-8-sig")]
        process = subprocess.run(command, capture_output=True, text=True, check=True)
        result["attached_repeat"] = dict(expected=previous, actual=json.loads(process.stdout))
        (args.out / "attached_stdout.json").write_text(process.stdout, encoding="utf-8")
        (args.out / "attached_stderr.log").write_text(process.stderr, encoding="utf-8")
    (args.out / "legacy_audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
