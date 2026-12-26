"""Audit environmental sound candidates using official text and ZIP directory metadata only."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import itertools
import json
from pathlib import Path
import re
import struct
import sys
from time import perf_counter
from urllib.parse import parse_qs, urlsplit
from zipfile import ZipFile

RUN = Path(__file__).resolve().parent
sys.path[:0] = [str(RUN.parent/'QARC-NEXT-009'),str(RUN.parent/'QARC-NEXT-004')]
from audit_common import digest, dump, evidence, load, oi_taxonomy, reachability, write_csv
from domain_audit import ALLOW, DENY, covered_labels, family, records
from domain import fetch_slice

SEED = 'next-009-followup-fsd-cluster-20261227'
AST = '31088be8a3f6ef96416145c4b8d43c81f99eba7a'
META_SCOPE = 'directory metadata and annotated descriptions only'
# Edges identified against the pinned sorted publisher pair list. The binding check protects index changes.
# A label names the sound from the narrower source/event, under the publisher's stated definition.
KEEP = {
    3:'Road vehicle subtype: bus',4:'Road vehicle subtype: motorcycle',
    5:'Road vehicle subtype: truck',7:'Road vehicle subtype: car',
    13:'Explicit bird source in vocalization label',14:'Crow is a bird',
    27:'Chicken is a fowl',32:'Sliding door is a door',
    40:'Explicit engine source in starting label',53:'Cricket is an insect',
    74:'Domestic cat as described by ontology',75:'Domestic dog as described by ontology',
    76:'Subway system vehicles run on rails',77:'Train is a rail vehicle',
    78:'A raindrop is a specific rain event',81:'Hammer is a tool',82:'Powered tool is a tool',
    90:'Road vehicle subtype of vehicle',91:'Water vehicle subtype of vehicle',
    92:'Rail vehicle subtype of vehicle',93:'Aircraft subtype of vehicle',
    95:'Rain explicitly originates in liquid water',
    96:'Publisher description explicitly limits gurgling to flowing water',
    97:'Publisher description specifies flowing water as source',
    104:'Publisher definition specifies drill as powered tool',
    118:'Explicit car source',119:'Fixed-wing aircraft subtype of aircraft',
}
CONTEXT = {
    6:'Roadway aggregate may arise from traffic dynamics and non-motor sources',
    9:'Boom describes sound rather than cause',
    15:'Bell is a part or accessory of a bicycle',
    20:'Tick-tock may come from other sources',21:'Tick is generic metallic tap',
    24:'Hiss can originate from unrelated sources',25:'Growling can originate from several species',
    31:'Crackle is not specific to fire',33:'Doorbell is a separate signaling device',
    34:'Squeak is source-agnostic',35:'Tap is source-agnostic',36:'Knock is source-agnostic',
    37:'Slam is not restricted to doors',41:'Keyboard can produce sound without typing',
    42:'Typewriter class names a device rather than only the act of typing',
    73:'Waves include rivers, lakes and other water bodies',
    86:'Telephone is not a subtype of danger alarm',
    106:'Growling occurs with other animals',116:'Horn is an accessory and is not specific to cars',
    120:'Finger snapping is an action rather than a subtype of body part',
    121:'Clapping is an action rather than a subtype of body part'
}
URL_PATTERN = re.compile(r'https?://[^\s<>\[\]"\x27]+', re.I)
YT_ID = re.compile(r'[0-9A-Za-z_-]{11}\Z')
FSD_PATH = re.compile(r'^/people/[^/]+/sounds/(\d+)(?:/|$)', re.I)
ENV_TITLE = re.compile(r'[a-z]{4,}')


def source_references(meta):
    found = defaultdict(set)
    for href in URL_PATTERN.findall(meta['description']):
        url = urlsplit(href.rstrip('.,;)'))
        host = (url.hostname or '').lower()
        value = None
        if host in {'youtu.be','www.youtu.be'}:
            value = url.path.split('/')[1]
        elif host in {'youtube.com','www.youtube.com','m.youtube.com'}:
            value = (parse_qs(url.query).get('v') or [None])[0]
            if value is None and re.match(r'/(shorts|embed)/',url.path):
                value = url.path.split('/')[2]
        if value and YT_ID.fullmatch(value):
            found['youtube'].add(value)
        if host in {'freesound.org','www.freesound.org'}:
            match=FSD_PATH.search(url.path)
            if match:
                found['freesound'].add(match.group(1))
    return found


def normalized_title(meta):
    _, title = family(meta)
    return ' '.join(ENV_TITLE.findall(title))


def zip_index(local, name, published, disk_expected):
    total=published[name]['size']
    tail, tail_receipt=fetch_slice(name,total-65557,65557,total)
    end=tail.rfind(b'PK\x05\x06')
    if end<0:
        raise ValueError(f'{name}: missing ZIP directory end marker')
    _,disk,start_disk,n_here,n,size,start,comment=struct.unpack_from('<4s4H2IH',tail,end)
    if ((disk,start_disk)!=(disk_expected,disk_expected) or n!=n_here or end+22+comment!=len(tail)
            or start+size>total or start>total-len(tail)):
        raise ValueError(f'{name}: unexpected ZIP layout')
    data, receipt=fetch_slice(name,start,size,total)
    exact = {}
    at=0
    for _ in range(n):
        fields = struct.unpack_from('<4s6H3I5H2I',data,at)
        if fields[0]!=b'PK\x01\x02':
            raise ValueError(f'{name}: invalid central record')
        nl,xl,cl=fields[10:13]
        leaf=data[at+46:at+46+nl].decode('utf8').split('/')[-1]
        if leaf.endswith('.wav'):
            clip=leaf[:-4]
            if not clip.isdecimal() or clip in exact:
                raise ValueError(f'{name}: invalid or duplicate member ID')
            exact[clip]=(fields[7],fields[9])
        at+=46+nl+xl+cl
    if at!=len(data):
        raise ValueError(f'{name}: trailing bytes outside central records')
    (local/(name+'.central-directory.bin')).write_bytes(data)
    return exact,dict(users_media_bytes=0,central_directory_sha256=sha256(data).hexdigest(),
                      zip_members=len(exact),http=[tail_receipt,receipt])


def scan_audioset(file, watched):
    n=0
    match=set()
    prior=None
    with file.open(encoding='utf8') as stream:
        for row in stream:
            if row.startswith('#'):
                continue
            key=row.split(',',1)[0]
            if not YT_ID.fullmatch(key) or (prior is not None and key<=prior):
                raise ValueError(f'{file.name}: unsorted/repeated or invalid YouTube ID at {n+1}')
            prior=key
            n+=1
            if key in watched:
                match.add(key)
    return n,match


def candidate_rows(ext, out):
    previous=load(evidence('009')/'fsd-metadata-audit.json')
    for name,expected in previous['release_sha256'].items():
        if digest(ext/name)!=expected:
            raise ValueError(f'archived asset digest changed: {name}')
    with ZipFile(ext/'ground') as archive:
        dev,evaluation=(records(archive,part) for part in ('dev','eval'))
    with ZipFile(ext/'metadata') as archive:
        dev_meta,eval_meta = (json.loads(archive.read(f'FSD50K.metadata/{p}_clips_info_FSD50K.json'))
                              for p in ('dev','eval'))
        items=list(csv.DictReader(archive.read('FSD50K.metadata/collection/collection_eval.csv').decode().splitlines()))
        direct={r['fname']:covered_labels(r) for r in items}
    if set(direct)!=set(evaluation) or len(direct)!=len(items):
        raise ValueError('collection and propagated eval axes disagree')
    ontology=load(ext/'ontology-pinned')
    by={r['id']:r for r in ontology}
    source=load(evidence('005')/'audio-retry-ontology.json')
    edges=[tuple(p) for p in source['native_edges']]
    if len(edges)!=136 or edges!=sorted(edges):
        raise ValueError('publisher aligned edge table changed')
    if sha256(json.dumps(edges,separators=(',',':')).encode()).hexdigest() != '47afbb22bacc9ab5f5886a1770d7da0f733594f476886d23bb207b4b6bc09c66':
        raise ValueError('manual decisions are bound to a different edge index')
    children={v:frozenset(row['child_ids']) for v,row in by.items()}
    reachable_music={'/m/04rlf'}
    while extra:={b for a in reachable_music for b in children[a]}-reachable_music:
        reachable_music.update(extra)
    mids = {r['mid'] for r in load(evidence('004')/'domain-domains.json')['ast_alignment']['verified_index_and_name']}
    smoke=(RUN.parent/'QARC-NEXT-004/fsd-samples.txt').read_text().split()
    touched={family(eval_meta[k])[0] for k in smoke}
    dev_authors={family(row)[0] for row in dev_meta.values()}
    candidates={}
    for key,row in evaluation.items():
        info = eval_meta[key]
        uploader,title=family(info)
        labels=covered_labels(row)
        text=' '.join((info['title'],info['description'],' '.join(info['tags']),row['labels'].replace('_',' ')))
        if (key not in smoke and key not in dev and uploader not in touched|dev_authors
            and '/publicdomain/zero/' in info['license'] and uploader and title and ALLOW.search(text)
            and not DENY.search(text) and not labels & reachable_music and labels & mids):
            candidates[key]=labels
    ordering = sorted(candidates,key=lambda k:sha256(f'{previous["ordering_seed"]}:{k}'.encode()).hexdigest())
    if sha256(('\n'.join(ordering)+'\n').encode()).hexdigest()!=previous['ordered_candidate_id_list_sha256']:
        raise ValueError('NEXT-009 eligible metadata cohort could not be reproduced')
    reviewed=[]
    keep=[]
    for i,(a,b) in enumerate(edges):
        if b not in children[a]:
            raise ValueError('edge lacks original publisher source')
        if {a,b} & reachable_music or i in (11,12):
            status,reason='out of scope','on music ontology branch or dedicated singing label'
        elif i in KEEP:
            status,reason='candidate strict relation',KEEP[i]
            keep.append((a,b))
        elif i in CONTEXT:
            status,reason='reject for subtype constraint',CONTEXT[i]
        else:
            status,reason='defer','publisher parent-child link alone does not establish unconditional inclusion in this candidate scope'
        reviewed.append(dict(index=i,parent=a,parent_name=by[a]['name'],child=b,child_name=by[b]['name'],
                    disposition=status,rationale=reason,
                    direct_child_positives=sum(b in direct[k] for k in candidates),
                    direct_both_positives=sum({a,b}<=direct[k] for k in candidates),
                    propagated_both_positives=sum({a,b}<=v for v in candidates.values())))
    write_csv(out/'audio-edge-review.csv',reviewed)
    return dev,eval_meta,dev_meta,direct,candidates,keep,reviewed


def main(assets,out):
    start=perf_counter()
    ext=assets/'QARC-NEXT-004/external'
    local=assets/RUN.name
    dev,eval_meta,dev_meta,direct,candidates,keep,review=candidate_rows(ext,out)
    nodes=sorted({v for p in keep for v in p})
    _,graph=reachability(nodes,keep)
    oids,_=oi_taxonomy(assets)
    release={f['key']:f for f in load(ext/'fsdrecord')['files']}
    eval_zip,eval_receipt=zip_index(local,'FSD50K.eval_audio.zip',release,1)
    dev_zip,dev_receipt=zip_index(local,'FSD50K.dev_audio.zip',release,5)
    if set(eval_zip)!=set(eval_meta) or set(dev_zip)!=set(dev_meta):
        raise ValueError('archives do not match tabulated FSD data IDs')
    dev_checks=set(dev_zip.values())
    eval_checks=Counter(eval_zip.values())
    title_keys={normalized_title(m) for m in dev_meta.values()}
    links={k:source_references(eval_meta[k]) for k in candidates}
    watched=set(itertools.chain.from_iterable(v.get('youtube',()) for v in links.values()))
    ast_readme=local/'ast-release.md'
    if 'audioset_10_10_0.4593.pth' not in ast_readme.read_text(encoding='utf8'):
        raise ValueError('AST author source missing selected model')
    comparison={}
    known_training=set()
    for split in ('balanced_train','unbalanced_train'):
        fp=local/(split+'_segments.csv')
        rows,matches=scan_audioset(fp,watched)
        comparison[split]=dict(rows=rows,sha256=digest(fp),watched_matches=len(matches))
        known_training.update(matches)
    author_eval=local/'ast-author-eval-ids.csv'
    published_eval=set(author_eval.read_text(encoding='utf8').splitlines())
    if not all(YT_ID.fullmatch(key) for key in published_eval):
        raise ValueError('invalid AST author evaluation IDs')
    graph_mids=set(nodes)
    flags={}
    dev_ids=set(dev)
    for key in candidates:
        duplicate_flags={
            'cross_split_same_member_crc_and_size':eval_zip[key] in dev_checks,
            'eval_repeated_member_crc_and_size':eval_checks[eval_zip[key]]>1,
            'direct_freesound_link_to_dev':bool(links[key].get('freesound',set())&dev_ids),
            'exact_url_in_audioset_train':bool(links[key].get('youtube',set())&known_training),
            'informative_exact_title_seen_in_dev':len(normalized_title(eval_meta[key]).split())>=2
                                                   and normalized_title(eval_meta[key]) in title_keys,
            'no_direct_positive_on_reviewed_axis':not bool(direct[key]&graph_mids),
        }
        flags[key]={reason for reason,yes in duplicate_flags.items() if yes}
    candidates_set=set(candidates)
    total=Counter(dict.fromkeys(duplicate_flags,0))
    total.update(flag for found in flags.values() for flag in found)
    eligible=[key for key in candidates_set if not flags[key]]
    selected=[]
    speakers=set()
    for key in sorted(eligible,key=lambda k:sha256(f'{SEED}:{k}'.encode()).hexdigest()):
        speaker,_=family(eval_meta[key])
        if speaker not in speakers:
            speakers.add(speaker)
            selected.append(key)
    id_path=local/'fsd-metadata-reserve.json'
    dump(id_path,dict(ordering_seed=SEED,reserve_ids=selected,flags={k:sorted(v) for k,v in flags.items() if v}))
    all_direct=Counter(v for key in eligible for v in direct[key]&graph_mids)
    reserved_direct=Counter(v for key in selected for v in direct[key]&graph_mids)
    result=dict(scope=META_SCOPE,raw_eval_audio_bytes=0,official_ontology_sha256=digest(ext/'ontology-pinned'),
                edge_review_counts=dict(Counter(r['disposition'] for r in review)),
                candidate_graph=graph,candidate_mids=nodes,exact_visual_oid_mid_overlap=len(set(oids)&graph_mids),
                archive_directory_receipts={'dev':dev_receipt,'eval':eval_receipt},
                audioset_source=dict(ast_author_commit=AST,ast_readme_sha256=digest(ast_readme),publisher_train=comparison,
                    author_eval_rows=len(published_eval),author_eval_sha256=digest(author_eval),
                    metadata_candidates_with_explicit_youtube_refs=sum(bool(v.get('youtube')) for v in links.values()),
                    distinct_youtube_refs=len(watched),watched_matches_in_author_eval=len(published_eval&watched),
                    url_coverage_note='No metadata crosswalk for the rest; a zero exact reference hit does not bound media reuse.'),
                metadata_pool=len(candidates),flag_counts=dict(total),
                title_flag_role='conservative hold pending content review, not a duplicate assertion',
                eligible_after_metadata_exclusions=len(eligible),maximum_one_per_uploader=len(selected),
                reserve_seed=SEED,local_reserve_manifest_sha256=digest(id_path),
                eligible_known_direct_positive_cells=sum(all_direct.values()),
                eligible_mids_with_direct_positive=len(all_direct),
                eligible_edges_with_direct_child_positive=sum(b in all_direct for a,b in keep),
                reserved_mids_with_direct_positive=len(reserved_direct),
                reserved_edges_with_direct_child_positive=sum(b in reserved_direct for a,b in keep),
                original_ground_truth_missing_negatives=True,
                ready_for_formal=False,remaining=['recording content near duplicates and material authorization',
                     'signed AST training-origin limitation policy', 'independent acceptance of audio as primary second domain'],
                wall_seconds=perf_counter()-start)
    dump(out/'audio-admission.json',result)
    print(f'{len(candidates)} source records, {len(keep)} strict-candidate edges, {len(eligible)} filtered records, {len(selected)} uploader groups.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ('assets','out'):
        p.add_argument('--'+flag,type=Path,required=True)
    args=p.parse_args()
    main(args.assets,args.out)
