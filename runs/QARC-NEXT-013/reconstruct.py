"""Recover the query bit order using frozen caches and published coefficients."""
import argparse
from collections import Counter
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
from scipy.special import expit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'QARC-LONG-001'))
from io_long import bound, digest, dump, read, rows, token
from core import top
from datasets import audio, coco, oi
from models import grid
from verify_public import PERMUTATIONS, SOURCE, decode


def scores(dataset, recipe, data, meta, parameters):
    if recipe == 'fivefold' and dataset == 'OI':
        return meta['grid']
    if recipe in ('affine', 'cos_raw_numeric', 'cos_raw_equal'):
        return grid((data['cos'] + 1) * .5)
    logits = data['logits']
    if recipe == 'native':
        return grid(expit(logits))
    if recipe.startswith('platt'):
        values = np.empty_like(logits)
        covered = np.zeros(len(logits), dtype=bool)
        for rec in parameters:
            fold = rec['fold']
            mask = np.ones(len(logits), dtype=bool) if fold is None else meta['eval_folds'] == fold
            if np.any(covered & mask):
                raise ValueError('overlapping calibration coefficients')
            covered |= mask
            values[mask] = expit((logits[mask] - rec['mu']) * rec['slope'] / rec['sigma'] + rec['intercept'])
        if not covered.all():
            raise ValueError('incomplete calibration coefficients')
        return grid(values)
    values = data['cos'] if dataset == 'COCO' else logits
    if recipe == 'independent':
        return grid(expit((values - parameters['mu']) / parameters['sigma']))
    if recipe == 'fivefold':
        return grid(np.mean([expit((values - r['mu']) / r['sigma']) for r in parameters], axis=0))
    raise ValueError(f'unrecognized recipe {recipe}')


def write_shard(archive, source, orders, count, axis):
    codes = bytearray()
    assessed = Counter()
    for r in rows(source):
        key = (r.get('q'), r.get('r'), r['u']) if 'g' not in r else (None, None, r['u'])
        ordered = orders[key]
        labels = r['a']
        if list(sorted(ordered)) != labels:
            raise ValueError(f'query set differs: {source.name} {r["u"]}')
        code = PERMUTATIONS.index(tuple(labels.index(i) for i in ordered))
        parsed = decode(labels, code, r['m'])
        edits = {tuple(sorted(ordered[i] for i in range(4) if mask & 1 << i))
                 for mask in range(16) if r['m'] & 1 << mask}
        if set(parsed) != edits:
            raise ValueError(f'edit sets differ: {source.name} {r["u"]}')
        codes.append(code)
        assessed.update(rows=1, nonidentity_order=code != 0, tied_optimums=len(edits) > 1,
                        named_edit_set_changes=parsed != decode(labels, 0, r['m']))
        if 'g' in r and r['g'] == 0 and r['k']:
            expected = (tuple(sorted(axis.index(x) for x in ('/m/06mb1', '/m/07r10fb'))),)
            if parsed != expected:
                raise ValueError(f'FSD archived optimal edit names differ: {r["u"]}')
            assessed['baseline_audio_edits'] += 1
    if len(codes) != count:
        raise ValueError(f'sidecar row count differs: {source.name}')
    entry = source.name.removesuffix('.samples.jsonl.gz') + '.order'
    item = ZipInfo(entry, date_time=(1980, 1, 1, 0, 0, 0))
    archive.writestr(item, bytes(codes), compress_type=ZIP_DEFLATED, compresslevel=9)
    return dict(source=source.name, entry=entry, sha256=digest(source), **assessed)


def run(assets, out):
    src = SOURCE / 'evidence'
    pub_files = {name: sha for sha, name in
                 (line.split('  ', 1) for line in (SOURCE/'checksums.sha256').read_text(encoding='utf8').splitlines())}
    out.mkdir(parents=True, exist_ok=True)
    records = []
    sidecar = out/'query-order.zip'
    temporary = out/'query-order.zip.part'
    with ZipFile(temporary, 'w') as archive:
        for dataset, models, loader in [('OI', ('vit', 'siglip', 'oidv2'), oi),
                                        ('COCO', ('vit', 'rn50', 'siglip'), coco),
                                        ('FSD', ('ast',), lambda root, _: audio(root))]:
            for model in models:
                ids, axis, _, data, fixed, meta = loader(assets, model)
                units = [token(dataset, k) for k in ids]
                fixed_order = top(fixed, axis)
                for tier in ('primary', 'expanded'):
                    name = f'cal-{dataset}-{model}-{tier}'
                    data_file = name + '.samples.jsonl.gz'
                    stats_file = name + '.statistics.json'
                    stats = read(bound(src/stats_file, pub_files['evidence/'+stats_file]))
                    source = bound(src/data_file, pub_files['evidence/'+data_file])
                    if stats['axis'] != axis:
                        raise ValueError(f'label axis differs: {name}')
                    applicable = {r['recipe'] for r in stats['cells'] if r['status'] == 'PASS'}
                    lookup = {}
                    for recipe in sorted(applicable):
                        frozen = stats['parameters'].get(recipe)
                        order = top(scores(dataset, recipe, data, meta, frozen), axis)
                        for track, queries in [('fixed', fixed_order), ('own', order)]:
                            lookup.update(((track, recipe, unit), tuple(map(int, q))) for unit, q in zip(units, queries))
                    records.append(write_shard(archive, source, lookup, sum(r['executed'] for r in stats['cells']), axis))
                    print(name, records[-1]['rows'], flush=True)
                if dataset == 'FSD':
                    source = bound(src/'audio.samples.jsonl.gz', pub_files['evidence/audio.samples.jsonl.gz'])
                    stats = read(bound(src/'audio.statistics.json', pub_files['evidence/audio.statistics.json']))
                    lookup = {(None, None, unit): tuple(map(int, q)) for unit,q in zip(units, top(meta['grid'], axis))}
                    records.append(write_shard(archive, source, lookup, stats['rows'], axis))
    temporary.replace(sidecar)
    dump(out/'query-order.json', dict(schema=1, zip_sha256=digest(sidecar), shards=records,
         encoding='One uint8 per original decompressed JSONL row; lexicographic permutation of (0,1,2,3) indexes the sorted a array.',
         scope='LONG-001 frozen scores and published parameters, without optimization or inference'))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets', type=Path, required=True)
    p.add_argument('--out', type=Path, default=HERE/'evidence')
    a = p.parse_args()
    run(a.assets, a.out)
