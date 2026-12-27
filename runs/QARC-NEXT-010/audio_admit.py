"""Verify direct label semantics and cluster released environmental recordings by audible duplication."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
from math import gcd
from pathlib import Path
from time import perf_counter
import wave
from zipfile import ZipFile
import json

import numpy as np
from scipy.signal import correlate,resample_poly
from common import RUNS,bound,checked,digest,dump,evidence,load,read_csv
from audit_common import reachability
from domain_audit import family

RATE=8000
WINDOW=8000
HOP=4000


def signal(path):
    with wave.open(str(path),'rb') as f:
        if f.getnchannels()!=1 or f.getsampwidth()!=2:
            raise ValueError('non-mono PCM16 recording')
        rate=f.getframerate()
        pcm=f.readframes(f.getnframes())
    samples=np.frombuffer(pcm,dtype='<i2').astype(np.float32)
    div=gcd(RATE,rate)
    resampled=resample_poly(samples,RATE//div,rate//div)
    if len(resampled)<int(.3*RATE) or np.ptp(resampled)<=0:
        raise ValueError('silent, constant or too-short recording')
    return pcm,resampled


def fingerprints(samples):
    peak=float(np.max(np.abs(samples)))
    key=sha256(np.rint(np.abs(samples/peak)*16383).astype('<i2').tobytes()).hexdigest()
    signatures=[]
    offsets=[]
    for i in range(0,len(samples)-WINDOW+1,HOP):
        data=samples[i:i+WINDOW]
        if np.std(data)<max(2.,peak*.005):
            continue
        # Retain temporal detail from four subwindows and log-band contrast.
        blocks=data.reshape(4,WINDOW//4)
        spectrum=np.abs(np.fft.rfft(blocks*np.hanning(WINDOW//4),axis=1))
        bands=np.unique(np.rint(np.geomspace(2,spectrum.shape[1]-1,25)).astype(int))
        envelope=np.stack([np.log1p(spectrum[:,a:b].sum(axis=1)) for a,b in zip(bands[:-1],bands[1:])],axis=1)
        contrast=envelope-envelope.mean(axis=1,keepdims=True)
        x=contrast.ravel()
        scale=np.linalg.norm(x)
        if scale>0:
            signatures.append((x/scale).astype(np.float32))
            offsets.append(i)
    return key,signatures,offsets


def waveform_match(a,b,a_offset,b_offset):
    length=int(.75*RATE)
    center=RATE//8
    x=a[a_offset+center:a_offset+center+length].astype(float)
    lo=max(0,b_offset-RATE//2)
    hi=min(len(b),b_offset+WINDOW+RATE//2)
    y=b[lo:hi].astype(float)
    if len(x)!=length or len(y)<length:
        return 0.
    x-=x.mean()
    norm=np.linalg.norm(x)
    if norm==0:
        return 0.
    cum=np.r_[0.,np.cumsum(y)]
    cum2=np.r_[0.,np.cumsum(y*y)]
    var=(cum2[length:]-cum2[:-length])-(cum[length:]-cum[:-length])**2/length
    eps=np.maximum(var,1e-12)
    numerator=correlate(y,x,mode='valid',method='fft')
    return float(np.minimum(1.,np.abs(numerator)/(norm*np.sqrt(eps))).max())


def semantic(assets):
    path=assets/'QARC-NEXT-004/external/ontology-pinned'
    source=load(evidence('009')/'fsd-metadata-audit.json')
    checked(path,source['release_sha256']['ontology-pinned'])
    official={r['id']:r for r in load(path)}
    pinned=load(evidence('009-followup')/'audio-admission.json')
    rows=[r for r in read_csv(evidence('009-followup')/'audio-edge-review.csv') if r['disposition']=='candidate strict relation']
    nodes=sorted({r[k] for r in rows for k in ('parent','child')})
    if nodes!=pinned['candidate_mids'] or len(rows)!=27:
        raise ValueError('reviewed audio graph differs from candidate')
    examples={
       13:'The child explicitly denotes an avian vocalization; use publisher bird-source semantics.',
       78:'The child description restricts the sound to a drop of rain.',
       95:'The parent is moving liquid water; the rain description specifies liquid droplets.',
       96:'Use the publisher water-flow definition of gurgling, within environmental scope.',
       97:'The publisher restricts the stream sound to liquid water flowing.',
    }
    audit=[]
    for r in rows:
        a,b=official[r['parent']],official[r['child']]
        if b['id'] not in a['child_ids'] or a['restrictions'] or b['restrictions'] or not a['description'] or not b['description']:
            raise ValueError('candidate audio edge has unresolved publisher restrictions')
        note=examples.get(int(r['index']),r['rationale'])
        audit.append(dict(parent=a['id'],child=b['id'],reason=note,official_definition_sha256={
            'parent':sha256(a['description'].encode()).hexdigest(),'child':sha256(b['description'].encode()).hexdigest()}))
    align=load(evidence('004')/'domain-domains.json')['ast_alignment']['verified_index_and_name']
    index={r['mid']:r['out'] for r in align if r['mid'] in nodes}
    if sorted(index)!=nodes or len(set(index.values()))!=len(nodes):
        raise ValueError('candidate sound classes lack independent AST outputs')
    edges=[(r['parent'],r['child']) for r in audit]
    _,topology=reachability(nodes,edges)
    return nodes,edges,audit,index,topology


def prior_files(assets):
    fits=assets/'QARC-NEXT-005'
    found=[]
    for d in [assets/'QARC-NEXT-004/domain/wav',*(fits/version/folder for version in ('audio','audio-retry')
                    for folder in ('wav-fit','wav-analysis'))]:
        found.extend(sorted(d.glob('*.wav')))
    return found


def run(assets,out,ref):
    started=perf_counter()
    bound('audio-dedup-policy.json',ref)
    audio=out/'audio-media'
    pool=load(out/'audio-pool.json')
    rows=pool['fit'][:130]+pool['evaluation'][:220]
    nodes,edges,audit,index,graph=semantic(assets)
    materials=[]
    received=Counter()
    failures=[]
    for path in prior_files(assets):
        materials.append(dict(id=path.stem,role='prior',group='prior-'+path.stem,title=None,path=path))
    missing=0
    source_meta=assets/'QARC-NEXT-004/external/metadata'
    with ZipFile(checked(source_meta,load(evidence('009')/'fsd-metadata-audit.json')['release_sha256']['metadata'])) as zipped:
        labels={}
        for role in ('dev','eval'):
            labels.update(json.loads(zipped.read(f'FSD50K.metadata/{role}_clips_info_FSD50K.json')))
    for r in rows:
        key=r['id']
        receipt=audio/f'{key}.json'
        if not receipt.exists():
            missing+=1
            continue
        rec=load(receipt)
        received[(r['part'],rec['status'])]+=1
        if rec['status']=='verified':
            path=checked(audio/f'{key}.wav',rec['sha256'])
            materials.append(dict(id=key,role=r['part'],path=path,record=r,receipt=rec))
        else:
            failures.append(rec)
    for item in materials:
        if item['id'] not in labels:
            raise ValueError('local recording has no official source key')
        uploader,title=family(labels[item['id']])
        item.update(group=sha256(uploader.encode()).hexdigest(),
                    title=sha256(title.encode()).hexdigest() if len(title.split())>=2 else None)
    parents=list(range(len(materials)))

    def root(i):
        while parents[i]!=i:
            parents[i]=parents[parents[i]]
            i=parents[i]
        return i

    def connect(i,j):
        parents[root(i)]=root(j)

    signatures=[]
    offsets=[]
    owners=[]
    exact={}
    matched=[]
    for i,m in enumerate(materials):
        try:
            pcm,y=signal(m['path'])
        except (OSError,ValueError,wave.Error) as err:
            failures.append(dict(id=m['id'],role=m['role'],status='invalid for acoustic check',reason=str(err)))
            if m['role']!='prior':
                m['role']='invalid'
            continue
        nd,fp,starts=fingerprints(y)
        for kind,key in [('identical_wav',digest(m['path'])),('identical_PCM',sha256(pcm).hexdigest()),
                         ('normalized_PCM',nd),('uploader',m['group']),('title',m['title'])]:
            if not key:
                continue
            k=kind,key
            if k in exact:
                prior=exact[k]
                connect(i,prior)
                matched.append(dict(a=m['id'],b=materials[prior]['id'],reason=kind))
            else:
                exact[k]=i
        signatures.extend(fp)
        offsets.extend(starts)
        owners.extend([i]*len(starts))
    feature=np.stack(signatures)
    owners=np.asarray(owners)
    verified_pairs=set()
    from functools import lru_cache
    @lru_cache(maxsize=8)
    def values(i):
        return signal(materials[i]['path'])[1]
    total_candidates=0
    for low in range(0,len(feature),128):
        similarity=feature[low:low+128]@feature.T
        for ii,jj in zip(*np.where(similarity>=.985),strict=True):
            ii=low+ii
            a,b=int(owners[ii]),int(owners[jj])
            if ii>=jj or a==b or (a,b) in verified_pairs or root(a)==root(b):
                continue
            if materials[a]['role']==materials[b]['role']=='prior':
                continue
            total_candidates+=1
            coefficient=waveform_match(values(a),values(b),offsets[ii],offsets[jj])
            if coefficient>=.975:
                verified_pairs.add((a,b))
                connect(a,b)
                matched.append(dict(a=materials[a]['id'],b=materials[b]['id'],reason='acoustic_similarity',r=coefficient))
    groups=defaultdict(list)
    for i,m in enumerate(materials):
        groups[root(i)].append(m)
    chosen={'dev':[],'eval':[]}
    rejected=Counter()
    for group in groups.values():
        roles={m['role'] for m in group}
        if 'prior' in roles or 'invalid' in roles or len(roles)>1:
            cause='prior_or_cross_role_recording'
            for m in group:
                if m['role'] in chosen:
                    rejected[m['role'],cause]+=1
            continue
        role=next(iter(roles))
        if role not in chosen:
            continue
        m=group[0]
        group_key=sha256('|'.join(sorted(x['id'] for x in group)).encode()).hexdigest()
        chosen[role].append(dict(id=m['id'],group=group_key,uploader=m['group'],
             sha256=m['receipt']['sha256'],pcm_sha256=m['receipt']['pcm_sha256'],
             seconds=m['receipt']['seconds'],mids=m['record']['direct_mids'],license=m['record']['license']))
        rejected[role,'within_role_same_group']+=len(group)-1
    rank={row['id']:i for i,row in enumerate(rows)}
    for role in chosen:
        chosen[role].sort(key=lambda r:rank[r['id']])
    fit=chosen['dev'][:100]
    evals=chosen['eval']
    name=out/'audio-admitted-local.json'
    dump(name,dict(graph=graph,mids=nodes,edges=edges,ast_output_indices=index,fit=fit,eval=evals,
                  phase='media admission before model scores',dedup_freeze=ref,
                  fit_plus_reserve=len(chosen['dev']),training_media_known_overlap='unknown'))
    counts=Counter(v for r in evals for v in r['mids'])
    result=dict(ready=len(fit)>=100 and len(evals)>=100 and missing==0,missing_receipts=missing,
        proof='independent source collection, unknown model-training media overlap',graph=graph,semantic_audit=audit,
        compared_prior_files=sum(m['role']=='prior' for m in materials),compared_candidate_files=sum(m['role']!='prior' for m in materials),
        audio_fingerprint_count=len(feature),waveform_alignment_checks=total_candidates,
        duplicate_link_counts=dict(Counter(r['reason'] for r in matched)),links=matched,
        excluded={f'{k}/{s}':v for (k,s),v in rejected.items()},
        received={f'{k}/{s}':v for (k,s),v in received.items()},download_failures=failures,
        fit_available=len(chosen['dev']),fit_selected=len(fit),eval_selected=len(evals),
        eval_direct_mids=len(counts),eval_positive_cells=sum(counts.values()),
        recording_coverage_warning='unobserved source training media, heavy transforms and very short crops can escape checks',
        elapsed_seconds=perf_counter()-started,private_manifest_sha256=digest(name))
    dump(out/'audio-admission-final.json',result)
    print('Audio admission',len(fit),len(evals),'ready',result['ready'],'missing receipts',missing,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('assets','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--freeze',required=True)
    args=p.parse_args()
    run(args.assets,args.out,args.freeze)
