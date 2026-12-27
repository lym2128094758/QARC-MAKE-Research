"""Read frozen evidence without NumPy, the score cache, or model weights."""
import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import file_digest, sha256
from itertools import permutations
import json
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / 'QARC-LONG-001'
PERMUTATIONS = tuple(permutations(range(4)))


def sha(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        for line in stream:
            yield json.loads(line)


def decode(labels, code, bitmap):
    """Return canonical label sets for each optimum; infeasible maps to no sets."""
    if (len(labels) != 4 or labels != sorted(set(labels))
        or not 0 <= code < len(PERMUTATIONS) or not 0 <= bitmap < (1 << 16)):
        raise ValueError('invalid query-order evidence')
    ordered = [labels[i] for i in PERMUTATIONS[code]]
    return tuple(sorted(tuple(sorted(ordered[i] for i in range(4) if mask & (1 << i)))
                        for mask in range(16) if bitmap & (1 << mask)))


def inputs():
    expected = {}
    for line in (SOURCE/'checksums.sha256').read_text(encoding='utf8').splitlines():
        digest, name = line.split('  ', 1)
        expected[name] = digest
    return expected


def bind(name, expected):
    f = SOURCE/'evidence'/name
    if sha(f) != expected['evidence/'+name]:
        raise ValueError(f'published reference hash differs: {name}')
    return f


def verify_edits(location, expected):
    doc = read(location/'query-order.json')
    z = location/'query-order.zip'
    if doc['schema'] != 1 or sha(z) != doc['zip_sha256']:
        raise ValueError('query order archive digest or schema differs')
    names = {p.split('/')[1] for p in expected if p.startswith('evidence/cal-') and p.endswith('.samples.jsonl.gz')}
    names.add('audio.samples.jsonl.gz')
    supplied = [entry['source'] for entry in doc['shards']]
    if len(set(supplied)) != len(supplied) or set(supplied) != names:
        raise ValueError('wrong sidecar coverage')
    audio = read(bind('audio.statistics.json', expected))
    focus = {(r['u'], r['t']): tuple(sorted(audio['axis'].index(x) for x in r['edits']))
             for r in audio['positive']}
    tally = Counter()
    example = None
    found_focus = set()
    with ZipFile(z) as packed:
        if sorted(packed.namelist()) != sorted(r['entry'] for r in doc['shards']):
            raise ValueError('wrong archive member set')
        for shard in doc['shards']:
            f = bind(shard['source'], expected)
            if shard['sha256'] != expected['evidence/'+shard['source']]:
                raise ValueError(f'wrong row-order binding: {f.name}')
            counter = Counter()
            for record, code in zip(lines(f), packed.read(shard['entry']), strict=True):
                options = decode(record['a'], code, record['m'])
                if (not options and record['o'] != -1) or any(len(x) != record['o'] for x in options):
                    raise ValueError(f'optimum cardinality differs: {f.name} {record["u"]}')
                naive = decode(record['a'], 0, record['m'])
                changed = options != naive
                counter.update(rows=1, nonidentity_order=code != 0, tied_optimums=len(options)>1,
                               named_edit_set_changes=changed)
                if changed and example is None:
                    example = dict(shard=f.name, unit=record['u'], labels=record['a'], permutation_code=code,
                                   old_bitmap=record['m'], canonical_edit_sets=options, sorted_label_misread=naive)
                if f.name.startswith('audio.') and record['g'] == 0 and record['k']:
                    key = record['u'], record['t']
                    if key in found_focus or options != (focus[key],):
                        raise ValueError('published audio positive edit sets differ')
                    found_focus.add(key)
                    counter['baseline_audio_edits'] += 1
            if any(shard.get(k, 0) != v for k,v in counter.items()):
                raise ValueError(f'sidecar counters differ: {f.name}')
            tally.update(counter)
    if found_focus != focus.keys():
        raise ValueError('audio edit-set cross-check incomplete')
    return dict(**tally, shards=len(doc['shards']), example=example)


def verify_audio(expected):
    stats = read(bind('audio.statistics.json', expected))
    base_edges = {tuple(x) for x in stats['edges']}
    allowed = {frozenset(), *(frozenset((x,)) for x in base_edges),
        frozenset((('/m/0838f','/m/06mb1'),('/m/06mb1','/m/07r10fb')))}
    graphs = {}
    groups = defaultdict(dict)
    trace = bind('audio.samples.jsonl.gz', expected)
    for r in lines(trace):
        cell = groups[r['g'],r['t']]
        if r['u'] in cell or not 0 <= r['k'] <= r['d'] <= 1:
            raise ValueError('audio trace has duplicated or contradictory sample')
        cell[r['u']] = r
    transitions = Counter()
    see = set()
    for report in stats['variants']:
        t = (.15, .20, .30).index(report['tau'])
        key = report['variant'],t
        if key in see:
            raise ValueError(f'duplicate audio variant {key}')
        see.add(key)
        removed = frozenset(tuple(x) for x in report['removed'])
        if removed not in allowed or (report['variant']==0) != (not removed):
            raise ValueError(f'unexpected audio edge deletions: {key}')
        if graphs.setdefault(report['variant'], removed) != removed:
            raise ValueError(f'graph changed across audio budgets: {key}')
        edges = sorted(base_edges-removed)
        payload = json.dumps(edges,ensure_ascii=False,separators=(',',':')).encode()
        if sha256(payload).hexdigest()!=report['graph_sha']:
            raise ValueError(f'audio graph checksum differs: {key}')
        adjacency = defaultdict(list)
        for a,b in edges:
            adjacency[a].append(b)
        reachable = {}
        for a in stats['axis']:
            pending = list(adjacency[a])
            visited = set()
            while pending:
                b = pending.pop()
                if b not in visited:
                    visited.add(b)
                    pending.extend(adjacency[b])
            reachable[a] = visited
        if report['alternatives'] != {a+'>'+b:b in reachable[a] for a,b in removed}:
            raise ValueError(f'audio alternate path status differs: {key}')
        before, after = groups[0,t], groups[key]
        if len(before) != 219 or after.keys() != before.keys():
            raise ValueError('audio groups differ')
        for u in before:
            if after[u]['a'] != before[u]['a'] or after[u]['rain'] != before[u]['rain']:
                raise ValueError('audio queries or Rain query membership changed')
        summary = Counter()
        slices = {'rain': Counter(), 'no_rain': Counter(), 'outside_comparable': Counter()}
        for u, r in after.items():
            b = before[u]
            q = [stats['axis'][i] for i in r['a']]
            if bool(r['c']) != any(y in reachable[x] for x in q for y in q):
                raise ValueError(f'audio comparable-query flag differs: {key} {u}')
            both = b['d'] and r['d']
            summary.update(N=1, D=r['d'], K=r['k'], common_D=both, new_D=bool(r['d'] and not b['d']),
                           exit_D=bool(b['d'] and not r['d']),
                           gain_common=bool(both and r['k'] and not b['k']), loss_common=bool(both and b['k'] and not r['k']),
                           newly_eligible_positive=bool(not b['d'] and r['k']), exited_positive=bool(not r['d'] and b['k']))
            mask = 'rain' if r['rain'] else 'no_rain'
            slices[mask].update(N=1,D=r['d'],K=r['k'])
            if not r['rain'] and r['c']:
                slices['outside_comparable'].update(N=1,D=r['d'],K=r['k'])
        if any(report[k] != v for k,v in summary.items()):
            raise ValueError(f'audio paired transition disagreement: {key}')
        for name, block in slices.items():
            if any(report[name][k] != block[k] for k in ('N','D','K')):
                raise ValueError(f'audio branch disagreement: {key} {name}')
        transitions.update(variants=1, loss_common=summary['loss_common'], gain_common=summary['gain_common'])
    if len(see) != 87 or set(groups) != see or len(graphs)!=29 or set(graphs.values())!=allowed:
        raise ValueError('audio graph-budget coverage differs')
    return dict(**transitions, rows=sum(map(len, groups.values())))


def verify_m5(expected):
    raw = bind('m5.samples.jsonl.gz', expected)
    stored = read(bind('m5.statistics.json', expected))
    grouped = defaultdict(dict)
    for r in lines(raw):
        key = r['dataset'],r['model'],r['delta'],r['u']
        bucket = grouped[key]
        mask = r['mask']
        if mask in bucket:
            raise ValueError('repeated M5 unit and mask')
        bucket[mask] = r.get('cells', r.get('results'))
    counts = defaultdict(lambda: defaultdict(Counter))
    methods = {'exact','lowest','violation','det','random_all','full'}
    contract = Counter()
    for (*group, _), masks in grouped.items():
        group = tuple(group)
        contract[group] += 1
        if set(masks) != methods | {'random_repeats'} or len(masks['random_repeats']) != 50:
            raise ValueError('missing M5 strategy or random repeat')
        retained = {}
        labels = {}
        for name in methods:
            r = masks[name]
            vector = {a:y for a, _, y in r}
            if len(vector) != 4 or not set(vector.values()) <= {-1,0,1} or (labels and labels != vector):
                raise ValueError('M5 labels differ by strategy')
            labels = vector
            retained[name] = {a for a, keep, _ in r if keep}
            for a in retained[name]:
                counts[group][name][a,labels[a]] += 1
        if (retained['det'] != retained['exact'] & retained['lowest'] & retained['violation']
            or retained['full'] != retained['det'] & retained['random_all']):
            raise ValueError('M5 mask intersection differs')
    totals = Counter()
    for rec in stored['groups']:
        key = rec['dataset'],rec['model'],rec['delta']
        if rec['images'] != contract[key]:
            raise ValueError('wrong M5 image count')
        totals.update(contracts=1, image_contracts=rec['images'])
        for name, out in rec['masks'].items():
            table=counts[key][name]
            if out['cells'] != sum(table.values()):
                raise ValueError(f'M5 coverage differs: {key} {name}')
            found = {v['label'] for v in out['classes']}
            if found != {c for c, _ in table}:
                raise ValueError('M5 class support axis differs')
            attainable=0
            actual=0
            for a in out['classes']:
                counts_for_label = [table[a['label'],y] for y in (1,0,-1)]
                if counts_for_label != [a[k] for k in ('known_positive','known_negative','unknown')]:
                    raise ValueError('M5 per-class support differs')
                p,n,u=counts_for_label
                actual+=bool(p and n)
                attainable+=u >= int(p==0)+int(n==0)
            if (actual,attainable)!=(out['actual_AP_classes'],out['attainable_AP_classes']):
                raise ValueError(f'M5 class-level estimability differs: {key} {name}')
            if name=='det':
                totals.update(deterministic_known_cells=sum(v for (_,y),v in table.items() if y!=-1),
                              deterministic_observed_AP_classes=actual,deterministic_attainable_AP_classes=attainable)
        totals.update(empty_full=rec['masks']['full']['cells']==0,
                      full_cells=rec['masks']['full']['cells'],
                      deterministic_cells=rec['masks']['det']['cells'])
    return dict(totals)


def verify(location):
    expected = inputs()
    result = dict(edit_masks=verify_edits(location, expected),audio=verify_audio(expected),m5=verify_m5(expected))
    if result['edit_masks']['rows'] != 832779:
        raise ValueError('unexpected frozen total')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, default=HERE/'evidence')
    parser.add_argument('--out', type=Path)
    a = parser.parse_args()
    output = json.dumps(verify(a.evidence), ensure_ascii=False, indent=2) + '\n'
    if a.out:
        tmp = a.out.with_suffix('.part')
        tmp.write_bytes(output.encode())
        tmp.replace(a.out)
    print(output, end='')
