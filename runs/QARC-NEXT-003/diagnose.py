"""Run the locked exploratory protocol on SHA-verified public scores."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, TimeoutError
import csv
from fractions import Fraction
import gzip
from hashlib import file_digest, sha256
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np

RUN = Path(__file__).resolve().parent
sys.path[:0] = [str(RUN.parent / "QARC-NEXT-001"), str(RUN.parents[1] / "archive/mechanism-20261225")]
from asset_preflight import hierarchy
from qarc_v2.exact import solve_l0_enum, solve_a
from qarc_v2.matching import select_antichain
from qarc_v2.model import Hierarchy, Problem

SCALE = 25 * (1 << 40)
EPS = SCALE // 10
TAUS = (15 * SCALE // 100, SCALE // 5, 3 * SCALE // 10)
MODEL_FILES = {m: f"predictions/{m}-full/scores.npz" for m in ("vit", "rn50")}
PROTOCOL = json.loads((RUN / "protocol.json").read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def dump(path, data):
    temp = path.with_suffix(path.suffix + ".part")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    temp.replace(path)


def save_rows(path, rows):
    temp = path.with_suffix(path.suffix + ".part")
    with temp.open("wb") as stream, gzip.GzipFile(fileobj=stream, filename="", mode="wb", mtime=0) as zipped:
        for row in rows:
            zipped.write((json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n").encode())
    temp.replace(path)


def read_rows(path):
    with gzip.open(path, "rt", encoding="utf8") as stream:
        yield from map(json.loads, stream)


def load(data_root, siglip=None):
    previous = RUN.parent / "QARC-NEXT-002/evidence"
    expected = json.loads((previous / "verification.json").read_bytes())["local_artifacts"]
    input_hashes = {}
    for name in ["labels.npz", *MODEL_FILES.values()]:
        actual = digest(data_root / name)
        if actual != expected[name]["sha256"]:
            raise ValueError(f"incorrect input digest: {name}")
        input_hashes[name] = actual
    data = {}
    for model, name in MODEL_FILES.items():
        with np.load(data_root / name, allow_pickle=False) as file:
            data[model] = {k: file[k] for k in ("ids", "mids", "scores", "fold_assignment")}
    ids, mids = tuple(data["vit"]["ids"].tolist()), tuple(data["vit"]["mids"].tolist())
    if len(set(ids)) != 3000 or len(set(mids)) != 601 or ids != tuple(sorted(ids)):
        raise ValueError("unexpected public axes")
    fold_order = np.argsort(np.random.default_rng(2027).permutation(3000)) % 5
    if siglip is not None:
        receipt = json.loads((siglip.parent / "summary.json").read_bytes())
        actual = digest(siglip)
        if receipt["mode"] != "full" or actual != receipt["npz_sha256"]:
            raise ValueError("incorrect SigLIP artifact")
        with np.load(siglip, allow_pickle=False) as file:
            data["siglip"] = {k: file[k] for k in ("ids", "mids", "scores", "fold_assignment")}
        input_hashes["siglip-full/scores.npz"] = actual
    for model, item in data.items():
        if (item["ids"].tolist() != list(ids) or item["mids"].tolist() != list(mids)
                or not np.array_equal(item["fold_assignment"], fold_order)
                or item["scores"].shape != (3000, 601) or item["scores"].dtype != np.float32):
            raise ValueError(f"misaligned model: {model}")
        raw = item["scores"].astype(np.float64)
        scaled = np.rint(np.ldexp(raw, 40)).astype(np.int64)
        if not np.array_equal(np.ldexp(scaled.astype(np.float64), -40), raw) or not np.all((raw >= 0) & (raw <= 1)):
            raise ValueError(f"score cannot be represented on the locked exact lattice: {model}")
        data[model] = scaled * 25
    with np.load(data_root / "labels.npz", allow_pickle=False) as file:
        id_index = {v: i for i, v in enumerate(file["ids"].tolist())}
        mid_index = {v: i for i, v in enumerate(file["mids"].tolist())}
        if set(id_index) != set(ids) or set(mid_index) != set(mids):
            raise ValueError("annotation keys differ from scores")
        ix = np.ix_([id_index[v] for v in ids], [mid_index[m] for m in mids])
        labels = file["labels"][ix]
        counts = Counter(labels.ravel().tolist())
        if counts != {1: 10213, 0: 4968, -1: 1787819} or not np.array_equal(file["known"][ix], labels != -1):
            raise ValueError("annotation values or mask differ from NEXT-002")
    graph_path = data_root / "papers/bbox_labels_600_hierarchy.json"
    source = json.loads((previous / "public-source.json").read_bytes())
    input_hashes["hierarchy"] = digest(graph_path)
    if input_hashes["hierarchy"] != source["metadata"][graph_path.name]["sha256"]:
        raise ValueError("incorrect hierarchy hash")
    links, topology = hierarchy(graph_path, set(mids))
    if len(links) != 557 or topology["weak_components"] != 77:
        raise ValueError(f"unexpected topology: {topology}")
    graph = Graph(mids, links)
    with (previous / "images.csv").open(encoding="utf8", newline="") as stream:
        provenance = {r["ImageID"]: r["source"] for r in csv.DictReader(stream)}
    fallback = sorted(i for i in ids if provenance[i] != "cvdf")
    if len(fallback) != 6:
        raise ValueError("unexpected thumbnail set")
    receipt = dict(inputs=input_hashes, images=len(ids), labels=len(mids), label_counts=counts,
                   fold_counts=np.bincount(fold_order).tolist(), topology=topology,
                   strict_reachable_pairs=len(graph.p), thumbnail_ids=fallback, score_scale=SCALE)
    return graph, ids, data, labels, receipt


class Graph:
    def __init__(self, mids, links):
        self.mids = mids
        self.n = len(mids)
        idx = {m: i for i, m in enumerate(mids)}
        edges = sorted((idx[p], idx[c]) for p, c in links)
        self.reference = Hierarchy(self.n, [(p, c, ".10") for p, c in edges])
        self.ep, self.ec = np.array(edges, dtype=int).T
        triples = [(p, c, int(x * SCALE)) for p in range(self.n)
                   for c, x in self.reference.distances(p).items() if p != c]
        self.p, self.c, self.d = np.array(triples, dtype=np.int64).T
        self.dist = {(p, c): d for p, c, d in triples}
        self.anc = defaultdict(set)
        self.desc = defaultdict(set)
        for p, c, _ in triples:
            self.anc[c].add(p)
            self.desc[p].add(c)
        self.components = np.arange(self.n)
        for p, c in edges:
            self.components[self.components == self.components[c]] = self.components[p]
        if len(set(self.components)) != 77:
            raise ValueError("component check failed")
        depth = [0] * self.n
        for p in self.reference.order:
            for c, _ in self.reference.outgoing[p]:
                depth[c] = max(depth[c], depth[p] + 1)
        groups = defaultdict(list)
        for p, c in edges:
            groups[depth[p]].append((p, c))
        self.layers = [np.array(groups[i], dtype=int).T for i in sorted(groups)]
        self.comparable = [frozenset(self.anc[i] | self.desc[i]) for i in range(self.n)]
        self.lex = np.array([sorted(mids).index(m) for m in mids])

    def witness(self, low, high):
        z = high.copy()
        for p, c in self.layers:
            np.minimum.at(z, c, z[p] + EPS)
        if np.any(z < low):
            return None
        return z

    def verify(self, z, low, high):
        return bool(np.all(z >= low) and np.all(z <= high) and np.all(z[self.ec] - z[self.ep] <= EPS))


def seed_for(seed, *keys):
    return int.from_bytes(sha256(":".join(map(str, (seed, *keys))).encode()).digest()[:8], "big")


def query_sets(graph, s, iid):
    order = np.lexsort((graph.lex, -s)).tolist()
    for k in PROTOCOL["query"]["top_k"]:
        yield "top", k, order[:k]
    eligible = [v for v in order if s[v] >= SCALE // 2][:8]
    yield "threshold", 0, eligible
    k = PROTOCOL["query"]["control_k"]
    rng = np.random.default_rng(seed_for(20261226, iid, k))
    yield "random", k, sorted(rng.choice(graph.n, k, replace=False).tolist(), key=order.index)
    antichain = []
    for v in order:
        if not graph.comparable[v].intersection(antichain):
            antichain.append(v)
        if len(antichain) == k:
            break
    if len(antichain) < k:
        antichain = select_antichain(graph.reference, k) or []
    yield "antichain", k, list(antichain)
    ranks = {v: i for i, v in enumerate(order)}
    for name, groups in (("shared_ancestor", graph.desc), ("shared_descendant", graph.anc)):
        options = [tuple(sorted(ranks[v] for v in group)[:k]) for group in groups.values() if len(group) >= k]
        yield name, k, [order[i] for i in min(options)] if options else []


def maximum_fixed(nodes, conflicts):
    """Dilworth matching with alternating-reachability antichain recovery."""
    nodes = sorted(nodes)
    adjacent = {a: [b for b in nodes if (a, b) in conflicts] for a in nodes}
    right = {}

    def augment(a, visited):
        for b in adjacent[a]:
            if b not in visited:
                visited.add(b)
                if b not in right or augment(right[b], visited):
                    right[b] = a
                    return True
        return False

    for a in nodes:
        augment(a, set())
    left = {a: b for b, a in right.items()}
    queue = [a for a in nodes if a not in left]
    seen_l, seen_r = set(queue), set()
    for a in queue:
        for b in adjacent[a]:
            if b == left.get(a) or b in seen_r:
                continue
            seen_r.add(b)
            if b in right and right[b] not in seen_l:
                seen_l.add(right[b])
                queue.append(right[b])
    fixed = seen_l - seen_r
    if len(fixed) != len(nodes) - len(right) or any(a in fixed and b in fixed for a, b in conflicts):
        raise ArithmeticError("matching recovery failed")
    return fixed


class Scores:
    def __init__(self, graph, scores):
        self.g, self.s = graph, scores
        gaps = scores[graph.c] - scores[graph.p] - graph.d
        mask = gaps > 0
        self.p, self.c, self.gap = graph.p[mask], graph.c[mask], gaps[mask]
        self.by_budget = {}
        for tau in TAUS:
            half = self.gap > tau
            hard = self.gap > 2 * tau
            self.by_budget[tau] = (tuple(zip(self.p[half].tolist(), self.c[half].tolist())),
                                   tuple(zip(self.p[hard].tolist(), self.c[hard].tolist())))
        self.conflicts = {(int(a), int(b)): int(v) for a, b, v in zip(self.p, self.c, self.gap)}
        self.radius_cache = {}
        self.singleton_cache = {}

    def bounds(self, q, edits, tau, *, legacy=False, withdrawn=()):
        low = np.maximum(0, self.s - tau)
        high = np.minimum(SCALE, self.s + tau)
        fixed = list(set(q) - set(edits) - set(withdrawn))
        low[fixed] = high[fixed] = self.s[fixed]
        if not legacy:
            low[list(edits)], high[list(edits)] = 0, SCALE
        return low, high

    def a_radius(self, q):
        key = tuple(sorted(q))
        if key in self.radius_cache:
            return self.radius_cache[key]
        fix = np.zeros(self.g.n, dtype=np.int8)
        fix[list(q)] = 1
        mov = 2 - fix[self.p] - fix[self.c]
        if np.any(mov == 0):
            result = (None, False)
        else:
            radii = self.gap * (3 - mov)
            radius = int(radii.max(initial=0))
            components = set(self.g.components[list(q)])
            background_drives = ((radii == radius) & ~np.isin(self.g.components[self.p], list(components))).any()
            result = (radius, bool(background_drives and radius > 0))
        self.radius_cache[key] = result
        return result

    def rules(self, q, tau, legacy=False):
        half, hard = self.by_budget[tau]
        if any(legacy or (a not in q and b not in q) for a, b in hard):
            return None, None
        forced = set()
        for a, b in half:
            if a in q and (legacy or b not in q):
                forced.add(a)
            if b in q and (legacy or a not in q):
                forced.add(b)
        conflicts = {(a, b): self.conflicts[a, b] for a in q for b in q if (a, b) in self.conflicts}
        return forced, conflicts

    def l0(self, q, tau, legacy=False, witness=True):
        q = set(q)
        forced, conflicts = self.rules(q, tau, legacy)
        if forced is None:
            return None, []
        fixed = maximum_fixed(q - forced, conflicts)
        edits = sorted(q - fixed)
        if witness:
            lo, hi = self.bounds(q, edits, tau, legacy=legacy)
            z = self.g.witness(lo, hi)
            if z is None or not self.g.verify(z, lo, hi) or set(edits) != {v for v in q if z[v] != self.s[v]}:
                raise ArithmeticError("L0 witness disagrees with matching")
        return len(edits), edits

    def singletons(self, q, tau, legacy):
        result = []
        for v in q:
            key = (v, tau, legacy)
            if key not in self.singleton_cache:
                self.singleton_cache[key] = self.l0([v], tau, legacy, witness=False)[0]
            result.append(self.singleton_cache[key])
        return result


def row(graph, ids, data, model, i, siglip_only):
    iid = ids[i]
    state = Scores(graph, data[model][i])
    families = list(query_sets(graph, state.s, iid))
    if siglip_only:
        families = [families[0], ("fixed_vit", 4, next(query_sets(graph, data["vit"][i], iid))[2])]
    result = []
    for family, k, q in families:
        common = dict(id=iid, i=i, model=model, family=family, k=k, q=q)
        if not q:
            result.append(dict(common, status="empty" if family == "threshold" else "unmatched"))
            continue
        radius, background = state.a_radius(q)
        antichain = not any(b in graph.comparable[a] for a in q for b in q)
        for t, tau in enumerate(TAUS):
            start = time.perf_counter_ns()
            fresh, edit = state.l0(q, tau)
            legacy, oldedit = state.l0(q, tau, True)
            singles = state.singletons(q, tau, False)
            oldsingles = state.singletons(q, tau, True)
            if ((radius is not None and radius <= 2 * tau) != (fresh == 0) or
                    (fresh is None and legacy is not None) or
                    (fresh is not None and legacy is not None and fresh > legacy) or
                    (k == 1 and fresh != singles[0])):
                raise ArithmeticError(f"unexpected exact state {iid}/{model}/{family}/{q}/{t}")
            result.append(dict(common, status="evaluated", t=t, l0=fresh, edits=edit, legacy=legacy,
                               legacy_edits=oldedit, single=singles, legacy_single=oldsingles,
                               a2=radius, a_no_query_component=background, antichain=antichain,
                               solver_us=(time.perf_counter_ns() - start) // 1000))
    return result


def audit(graph, data, out, smoke):
    groups = defaultdict(lambda: defaultdict(list))
    for file in sorted(out.glob("batch-*.jsonl.gz")):
        for r in read_rows(file):
            if r["family"] != "top" or r["status"] != "evaluated":
                continue
            signature = (r["l0"], r["legacy"], tuple(sorted(r["single"], key=str)),
                         tuple(sorted(r["legacy_single"], key=str)))
            groups[r["model"], r["k"], r["t"]][signature].append(r)
    checked, failures = [], []
    for cell, states in sorted(groups.items()):
        for members in states.values():
            members.sort(key=lambda r: seed_for(20261226, *cell, r["id"]), reverse=True)
        ordered = sorted(states, key=str)
        limit = 3 if smoke else max(len(ordered), 30)
        selected = []
        while len(selected) < limit and any(states.values()):
            for s in ordered:
                if states[s] and len(selected) < limit:
                    selected.append(states[s].pop())
        for r in selected:
            start = time.perf_counter()
            scores = tuple(Fraction(int(v), SCALE) for v in data[r["model"]][r["i"]])
            problem = Problem(graph.reference, scores, r["q"], Fraction(TAUS[r["t"]], SCALE))
            try:
                opts = solve_l0_enum(problem), solve_l0_enum(problem, legacy=True)
                a = solve_a(problem)
                actual = (opts[0].value, opts[1].value, a.value)
                expected = (r["l0"], r["legacy"], None if r["a2"] is None else Fraction(r["a2"], 2*SCALE))
                if actual != expected:
                    failures.append(dict(r, actual=list(map(str, actual)), expected=list(map(str, expected))))
                if time.perf_counter() - start > PROTOCOL["enumeration"]["timeout_seconds"]:
                    failures.append(dict(r, error="independent audit exceeded wall limit"))
                checked.append(dict(model=r["model"], k=r["k"], t=r["t"], id=r["id"],
                                    q=r["q"], l0=r["l0"], legacy=r["legacy"], a2=r["a2"],
                                    seconds=time.perf_counter() - start))
            except (ArithmeticError, ValueError) as exc:
                failures.append(dict(r, error=str(exc)))
        print(f"independent enumeration {cell}: {len(selected)} of {len(ordered)} states", flush=True)
    dump(out / "independent-audit.json", dict(checks=checked, failures=failures))
    if failures:
        raise ArithmeticError(f"independent audit has {len(failures)} failures")


def run(args):
    start = time.perf_counter()
    graph, ids, data, _, receipt = load(args.data, args.siglip)
    receipt.update(protocol_sha256=digest(RUN / "protocol.json"),
                   source_sha256=digest(Path(__file__)), version=subprocess.check_output(
                       ["git", "-C", str(RUN), "rev-parse", "HEAD"], text=True).strip(),
                   python=sys.version, platform=platform.platform(), numpy=np.__version__)
    args.out.mkdir(parents=True, exist_ok=True)
    lock = args.out / "inputs.json"
    if lock.exists() and json.loads(lock.read_bytes()) != json.loads(json.dumps(receipt)):
        raise ValueError("checkpoint input, code or protocol changed")
    dump(lock, receipt)
    if args.audit:
        audit(graph, data, args.out, args.smoke)
        return
    batch = PROTOCOL["execution"]["batch_images"]
    models = ("siglip",) if args.siglip else ("vit", "rn50")
    size = PROTOCOL["execution"]["smoke_images"] if args.smoke else len(ids)
    files = []
    for model in models:
        for first in range(0, size, batch):
            elapsed = time.perf_counter() - start
            if elapsed > PROTOCOL["execution"]["wall_limit_seconds_per_run"]:
                raise TimeoutError("wall limit reached; completed batches retained")
            end = min(size, first+batch)
            path = args.out / f"batch-{model}-{first:04d}-{end:04d}.jsonl.gz"
            if not path.exists():
                records = [r for i in range(first, end) for r in row(graph, ids, data, model, i, bool(args.siglip))]
                save_rows(path, records)
            files.append(dict(file=path.name, sha256=digest(path), bytes=path.stat().st_size))
            print(f"{model} images {end}/{size}; {time.perf_counter()-start:.2f}s", flush=True)
    try:
        import psutil
        peak = psutil.Process().memory_info().peak_wset
    except (ImportError, AttributeError):
        peak = None
    dump(args.out / "runtime.json", dict(wall_seconds=time.perf_counter()-start, peak_working_set_bytes=peak,
                                         batches=files, models=models, images_per_model=size))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--siglip", type=Path)
    run(parser.parse_args())
