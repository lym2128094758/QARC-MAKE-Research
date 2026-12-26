""" Audit official FSD50K source, license, ontology and split metadata only. """
import argparse
import csv
import json
import re
from collections import Counter
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

from audit_common import RUNS, digest, dump, evidence, load, oi_taxonomy, reachability

ALLOW = re.compile(r'\b(door|water|rain|wind|footsteps?|keyboard|typing|wood|paper|squeak|splash|drip|pour|creak|knock|ocean|waves|thunder|river|stream|puddle|shower|flush|drain|faucet|sink|drill|bicycle|train|motor|fan|engine|dog|bird|frog|insect)\b', re.I)
DENY = re.compile(r'music|melod|song|singing|instrument|rhythm|guitar|piano|drum|violin|flute|chord|chime|organ\b|bass\b|beat\b|radio|television|voice|speech|talking|vocal|lyrics?|remix|synth|concert|sample pack', re.I)


def records(zipped, part):
    member = f'FSD50K.ground_truth/{part}.csv'
    entries = list(csv.DictReader(zipped.read(member).decode().splitlines()))
    rows = {r['fname']: r for r in entries}
    if len(rows) != len(entries):
        raise ValueError('duplicate Freesound ground truth key')
    return rows


def family(meta):
    title = re.sub(r'[^a-z ]', '', meta['title'].lower().rsplit('.', 1)[0]).strip()
    return meta['uploader'].strip().casefold(), title


def covered_labels(row):
    return set(row['mids'].split(','))


def main(assets, out):
    external = assets / 'QARC-NEXT-004/external'
    prior = evidence('005')
    known_ontology = load(prior / 'audio-retry-ontology.json')
    with ZipFile(external / 'ground') as zipped:
        dev, evaluation = records(zipped, 'dev'), records(zipped, 'eval')
        vocabulary = {r[2] for r in csv.reader(zipped.read('FSD50K.ground_truth/vocabulary.csv').decode().splitlines())}
    with ZipFile(external / 'metadata') as zipped:
        dev_meta, eval_meta = (json.loads(zipped.read(f'FSD50K.metadata/{part}_clips_info_FSD50K.json'))
                               for part in ('dev','eval'))
    if set(dev) != set(dev_meta) or set(evaluation) != set(eval_meta):
        raise ValueError('official metadata and annotation axes disagree')

    alignment = load(evidence('004') / 'domain-domains.json')['ast_alignment']['verified_index_and_name']
    index = {r['mid']: int(r['index']) for r in csv.DictReader((external / 'classindex').read_text(encoding='utf8').splitlines())}
    config = load(external / 'ast/config.json')['id2label']
    for row in alignment:
        if index[row['mid']] != row['out'] or config[str(row['out'])] != row['official_AudioSet_label']:
            raise ValueError('checkpoint column disagreement')
    mids = {r['mid'] for r in alignment}
    if len(mids) != 192 or len(vocabulary) != 200 or not mids <= vocabulary:
        raise ValueError('unexpected annotation or model MID axis')
    ontology = load(external / 'ontology-pinned')
    edges = {(r['id'], c) for r in ontology for c in r['child_ids']}
    induced = {edge for edge in edges if set(edge) <= mids}
    if induced != {tuple(e) for e in known_ontology['native_edges']}:
        raise ValueError('current direct ontology edges differ from archival map')
    _, graph = reachability(sorted(mids), induced)
    leaves_by_music = {'/m/04rlf'}
    while extra := {b for a, b in edges if a in leaves_by_music} - leaves_by_music:
        leaves_by_music.update(extra)

    smoke_path = RUNS / 'QARC-NEXT-004/fsd-samples.txt'
    smoke = set(smoke_path.read_text(encoding='utf8').split())
    dev_prior = {row['id'] for kind in ('fit', 'analysis')
                 for row in load(prior / f'audio-retry-{kind}-media.json')['rows']}
    if len(smoke) != 16 or not smoke <= evaluation.keys() or len(dev_prior) != 400 or not dev_prior <= dev.keys():
        raise ValueError('unexpected audio source exposure inventory')
    excluded_groups = {family(eval_meta[key]) for key in smoke}
    excluded_uploaders = {u for u, _ in excluded_groups}
    dev_groups = {family(row) for row in dev_meta.values()}
    dev_uploaders = {u for u, _ in dev_groups}
    eval_groups = {family(row) for row in eval_meta.values()}
    licenses = Counter(row['license'] for row in eval_meta.values())
    excluded = Counter()
    candidate = []
    candidate_labels = Counter()
    for key, row in evaluation.items():
        info = eval_meta[key]
        uploader, title = family(info)
        known = covered_labels(row) & mids
        text = ' '.join((info['title'], info['description'], ' '.join(info['tags']), row['labels'].replace('_',' ')))
        if key in smoke:
            excluded['previous frontend media ID'] += 1
        elif key in dev or uploader in dev_uploaders:
            excluded['dev overlap by ID or uploader'] += 1
        elif uploader in excluded_uploaders or (uploader,title) in excluded_groups:
            excluded['prior frontend uploader or title group'] += 1
        elif '/publicdomain/zero/' not in info['license'] or not uploader or not title:
            excluded['not CC0 or incomplete grouping metadata'] += 1
        elif not ALLOW.search(text) or DENY.search(text) or covered_labels(row) & leaves_by_music:
            excluded['outside environmental metadata scope'] += 1
        elif not known:
            excluded['no mapped positive annotation'] += 1
        else:
            candidate.append(key)
            candidate_labels.update(known)
    oi, _ = oi_taxonomy(assets)
    group_counts = Counter(family(eval_meta[key]) for key in candidate)
    uploader_counts = Counter(family(eval_meta[key])[0] for key in candidate)
    # This orders metadata for screening only. A training-origin/PCM gate must run before allocation.
    seed = 'qarc-next-009-fsd-audit-v1'
    ordered = sorted(candidate, key=lambda key: sha256(f'{seed}:{key}'.encode()).hexdigest())
    dump(out / 'fsd-metadata-audit.json', dict(
        modality='real audio (Freesound); separate from supervised visual model',
        resolved_version='Zenodo 4060432',
        release_sha256={name:digest(external / name) for name in ('metadata','ground','ontology-pinned','classindex','ast/config.json','ast/model.safetensors')},
        eval_clips=len(evaluation), dev_clips=len(dev), eval_distinct_uploaders=len({u for u,_ in eval_groups}),
        dev_distinct_uploaders=len(dev_uploaders), dev_eval_id_overlap=len(set(dev) & set(evaluation)),
        dev_eval_group_overlap=len(dev_groups & eval_groups),
        dev_eval_uploader_overlap=len(dev_uploaders & {u for u,_ in eval_groups}),
        prior_eval_frontend_ids=len(smoke), prior_dev_used=len(dev_prior), licenses=dict(licenses), exclusion_counts=dict(excluded),
        graph=graph, ground_truth_vocabulary=len(vocabulary), map_missing=sorted(vocabulary-mids),
        oid_exact_mid_overlap=len(set(oi)&mids), oid_media_unit_overlap='different media; shared recordings via other sources not tested',
        screen_candidates=len(candidate), distinct_candidate_uploaders=len(uploader_counts),
        distinct_candidate_title_groups=len(group_counts),
        title_groups_with_multiple_clips=sum(n>1 for n in group_counts.values()),
        candidate_known_positive_cells=sum(candidate_labels.values()), candidate_positive_mid_count=len(candidate_labels),
        candidate_annotated_parent_scope='official propagated positive annotations; absence is not explicit negative',
        training_overlap='AST trained on AudioSet/YouTube; no authoritative PCM/recording-family crosswalk with Freesound',
        ordering_seed=seed, ordered_candidate_id_list_sha256=sha256(('\n'.join(ordered)+'\n').encode()).hexdigest(),
        raw_eval_media_accessed=0, pilot_fit_units='earlier development fit 100, not refit in this audit',
        unresolved=['Actual audio contents/near duplicates, training-source overlap, selection of a fit/eval cluster policy, approval as second domain'],
    ))
    print(f'FSD50K evaluation {len(evaluation)}, metadata screened {len(candidate)} candidates from {len(uploader_counts)} uploaders')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    main(args.assets, args.out)
