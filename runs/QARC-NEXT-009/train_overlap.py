"""Match the two old V4 validation cohorts against only the official V2 train metadata member."""
import argparse
import base64
import csv
import io
from pathlib import Path
import re
import tarfile
from time import perf_counter

from audit_common import digest, dump, evidence, read_csv

FLICKR_ID = re.compile(r'flickr\.com/photos/[^/]+/(\d+)', re.I)
ARCHIVE = 'oidv2-images.tar.gz'


def source_id(record):
    matched = FLICKR_ID.search(record['OriginalLandingURL'])
    return matched.group(1) if matched else None


def main(assets, out):
    start = perf_counter()
    old = {r['ImageID'] for r in read_csv(evidence('002') / 'images.csv')}
    fit = {r['id'] for r in read_csv(evidence('005') / 'holdout-full-validation-manifest.csv')}
    if len(old) != 3000 or len(fit) != 1000 or old & fit:
        raise ValueError('unexpected V4 validation cohort axes')
    meta = assets / 'public-rebuild-v1/papers/validation-images-with-rotation.full.csv'
    known = {r['ImageID']: r for r in read_csv(meta) if r['ImageID'] in old | fit}
    if set(known) != old | fit:
        raise ValueError('missing V4 validation metadata')
    axis = {'id': old | fit, 'OriginalMD5': {r['OriginalMD5'] for r in known.values()} - {''},
            'OriginalURL': {r['OriginalURL'] for r in known.values()} - {''},
            'flickr_photo_id': {source_id(r) for r in known.values()} - {None}}
    match = {kind:set() for kind in axis}
    count = 0
    archive = assets / 'QARC-NEXT-009' / ARCHIVE
    if digest(archive,'md5') != base64.b64decode('nH19G5wZ9yx3rA+o4mleAA==').hex():
        raise ValueError('V2 metadata archive does not match publisher')
    with tarfile.open(archive,'r:gz') as bundle:
        member = bundle.next()
        if member.name != '2017_07/train/images.csv' or not member.isfile():
            raise ValueError('unexpected first metadata member')
        with io.TextIOWrapper(bundle.extractfile(member),encoding='utf8',newline='') as stream:
            records = csv.reader(stream)
            cols = next(records)
            fields = [cols.index(name) for name in ('ImageID','Subset','OriginalMD5','OriginalURL','OriginalLandingURL')]
            iid, split, md5, url, landing = fields
            for row in records:
                if len(row) != len(cols) or row[split] != 'train':
                    raise ValueError(f'invalid V2 train metadata row near line {records.line_num}')
                count += 1
                if row[iid] in axis['id']:
                    match['id'].add(row[iid])
                if row[md5] in axis['OriginalMD5']:
                    match['OriginalMD5'].add(row[md5])
                if row[url] in axis['OriginalURL']:
                    match['OriginalURL'].add(row[url])
                # Compare the ID segment even if host alias, username or suffix differ.
                if value := source_id({'OriginalLandingURL': row[landing]}):
                    if value in axis['flickr_photo_id']:
                        match['flickr_photo_id'].add(value)

    def summarize(selected):
        report = {}
        union = set()
        for kind, values in match.items():
            keys = {key for key in selected if (key if kind == 'id' else
                    source_id(known[key]) if kind == 'flickr_photo_id' else known[key][kind]) in values}
            report[kind] = len(keys)
            union.update(keys)
        return dict(images=len(selected), overlap_counts=report, any_exact_key_overlap=len(union),
                    matched_v4_ids=sorted(union),
                    source_md5_missing=sum(not known[key]['OriginalMD5'] for key in selected),
                    flickr_photo_id_missing=sum(source_id(known[key]) is None for key in selected))
    result = dict(archive_sha256=digest(archive), metadata_sha256=digest(meta), scanned_v2_train_rows=count,
                  old_validation=summarize(old), independent_fit_validation=summarize(fit),
                  limits='Train metadata membership is a conservative proxy, not training log. No visual near-duplicate check or unseen source-reuse proof. Official test data never queried.',
                  wall_seconds=perf_counter()-start)
    dump(out/'supervised-train-overlap.json', result)
    print({key:result[key]['overlap_counts'] for key in ('old_validation','independent_fit_validation')},flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args = p.parse_args()
    main(args.assets,args.out)
