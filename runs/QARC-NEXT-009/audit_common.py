"""Readers shared by the read-only NEXT-009 audits."""
import csv
import gzip
import json
from collections import defaultdict, deque
from hashlib import file_digest
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
REPO = RUNS.parent
TAUS = ('0.15', '0.20', '0.30')


def digest(path, algorithm='sha256'):
    with path.open('rb') as stream:
        return file_digest(stream, algorithm).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def dump(path, value):
    temp = path.with_suffix(path.suffix + '.part')
    with temp.open('w', encoding='utf8', newline='\n') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
    temp.replace(path)


def read_csv(path):
    with path.open(encoding='utf8', newline='') as stream:
        yield from csv.DictReader(stream)


def gz_rows(path):
    with gzip.open(path, 'rt', encoding='utf8') as stream:
        yield from map(json.loads, stream)


def write_csv(path, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', encoding='utf8', newline='') as stream:
        writer = csv.DictWriter(stream, columns, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def evidence(run):
    return RUNS / f'QARC-NEXT-{run}' / 'evidence'


def oi_taxonomy(assets):
    mids = (evidence('002') / 'mid-order.txt').read_text(encoding='utf8').splitlines()
    source = assets / 'public-rebuild-v1/papers/bbox_labels_600_hierarchy.json'
    expected = load(evidence('002') / 'public-source.json')['metadata'][source.name]['sha256']
    if digest(source) != expected:
        raise ValueError('Open Images hierarchy changed')
    edges = set()
    pending = [load(source)]
    allowed = set(mids)
    for parent in pending:
        for child in parent.get('Subcategory', []):
            edge = parent['LabelName'], child['LabelName']
            if set(edge) <= allowed:
                edges.add(edge)
            pending.append(child)
    return mids, sorted(edges)


def reachability(nodes, edges):
    children = defaultdict(set)
    degree = dict.fromkeys(nodes, 0)
    for a, b in set(edges):
        children[a].add(b)
        degree[b] += 1
    roots = [v for v in nodes if degree[v] == 0]
    ready = deque(roots)
    order = []
    remaining = degree.copy()
    while ready:
        a = ready.popleft()
        order.append(a)
        for b in sorted(children[a]):
            remaining[b] -= 1
            if remaining[b] == 0:
                ready.append(b)
    if len(order) != len(nodes):
        raise ValueError('hierarchy contains a cycle')
    below = {v: set() for v in nodes}
    depth = dict.fromkeys(nodes, 0)
    for a in reversed(order):
        for b in children[a]:
            below[a].add(b)
            below[a].update(below[b])
            depth[a] = max(depth[a], 1 + depth[b])
    return below, dict(nodes=len(nodes), edges=len(set(edges)), roots=len(roots), cyclic=False,
                       multiparent=sum(v > 1 for v in degree.values()),
                       max_indegree=max(degree.values(), default=0), max_depth=max(depth.values(), default=0),
                       max_outdegree=max(map(len, children.values()), default=0))


def smoke_manifest(assets):
    base = assets / 'public-rebuild-v1'
    original = evidence('002') / 'images.csv'
    archived = {r['ImageID']: r for r in read_csv(original)}
    if len(archived) != 3000:
        raise ValueError('unexpected published old cohort')
    picks = sorted(key for key, row in archived.items() if row['source'] == 'cvdf')[:100]
    receipts = {r['ImageID']: r for r in load(base / 'cohort-images.json')}
    for key in picks:
        record = receipts[key]
        path = base / 'images' / f'{key}.jpg'
        if record['source'] != 'cvdf' or record['sha256'] != archived[key]['sha256'] or digest(path) != record['sha256']:
            raise ValueError(f'source receipt or digest changed for {key}')
        yield key, path, record['sha256']
