"""Verify the release inventory, regenerated files, and frozen repository paths."""
import argparse
import ast
from itertools import combinations
from pathlib import Path
import re

from cleancheck import canonical
from io11 import BASE, digest, dump, git, read, table


def run(root, write):
    evidence = root/'evidence'
    result = read(evidence/'tables-rebuilt.json')
    clean = read(evidence/'A5-clean-room.json')
    ablation = read(evidence/'ablation-replay.json')
    audio = read(evidence/'audio-positive-audit.json')
    if (canonical(result) != clean['statistics_canonical_sha256']
        or result['counters']['verified_cells'] != 203 or len(result['verified_reuse']) != 13
        or len(list(table(evidence/'candidate-keys-normalized.csv'))) != 113
        or ablation['raw_rows'] != 27000 or len(audio['events']) != 7):
        raise ValueError('release evidence content or dimensions differ')
    for record in clean['stable_outputs']:
        filename = record['file']
        directory = root/'figures' if filename.startswith('figure-') else evidence
        if digest(directory/filename) != record['sha256']:
            raise ValueError(f'clean-room output differs: {filename}')
    paired = list(table(evidence/'paired-common.csv'))
    pairs = {(r['left_model'],r['right_model']) for r in paired if r['contrast']=='between_models'}
    check_models = ('vit','siglip','oidv2')
    if (len(paired)!=6 or any(r['tau']!='0.20' for r in paired)
        or pairs!=set(combinations(check_models,2))
        or {r['left_model'] for r in paired if r['contrast']=='own_vs_fixed'}!=set(check_models)):
        raise ValueError('paired comparison coverage or budget differs')
    for file in root.glob('*.py'):
        ast.parse(file.read_text(encoding='utf8'), filename=str(file))
    manifest=evidence/'delivery.json'
    for file in root.glob('*.md'):
        for link in re.findall(r'\]\(([^ )]+)\)', file.read_text(encoding='utf8')):
            path = link.split('#')[0]
            target = file.parent/path
            if path and not path.startswith('https://') and not (target.exists() or (write and target==manifest)):
                raise ValueError(f'broken relative link in {file.name}: {link}')
    for row in table(root/'A4-claim-evidence.csv'):
        if not (root/row['evidence']).is_file():
            raise ValueError(f"missing evidence for {row['claim_id']}")
    replay=read(evidence/'A0.json')
    repo=root.parents[1]
    for frozen, oid in replay['protected_tree_oids'].items():
        base=git(repo,'rev-parse',f'{BASE}:{frozen}').decode().strip()
        current=git(repo,'rev-parse',f'HEAD:{frozen}').decode().strip()
        if base!=current or current!=oid or git(repo,'status','--porcelain','--',frozen).strip():
            raise ValueError(f'frozen repository path changed: {frozen}')
    inventory={p.relative_to(root).as_posix():dict(sha256=digest(p),bytes=p.stat().st_size)
               for p in sorted(root.rglob('*')) if p.is_file() and p!=manifest and '__pycache__' not in p.parts}
    released=dict(baseline=BASE, scope='internal audit', independent_archive_cells=203,
                  verified_reuse_cells=13, frozen_trees=replay['protected_tree_oids'], files=inventory)
    if write:
        dump(manifest,released)
    elif read(manifest)!=released:
        raise ValueError('release inventory differs')
    print(f'Delivery validated: {len(inventory)} files; protected tree IDs match')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write',action='store_true')
    args=parser.parse_args()
    run(Path(__file__).resolve().parent,args.write)
