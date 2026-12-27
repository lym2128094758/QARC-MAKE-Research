"""Acquire only eligible CC0 environmental recordings from official split ZIP ranges."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
from http.client import IncompleteRead
from io import BytesIO
import json
from pathlib import Path
import re
import struct
import threading
from time import monotonic,sleep,perf_counter
from urllib.error import HTTPError,URLError
from urllib.request import Request,urlopen
import wave
from zipfile import ZipFile
import zlib

from common import HERE,RUNS,bound,digest,dump,evidence,load,read_csv
from domain_audit import ALLOW,DENY,covered_labels,family,records

BLIND_SEED='qarc-next-010-fit-v1'
MAX_BYTES=8*1024**2
LIMIT=threading.Lock()
NEXT=0.
# Track successful and failed attempts without request headers, cookies or personal handles.
SOURCE='https://zenodo.org/records/4060432/files/'


def ranges(name,start,count,size,events):
    global NEXT
    if not 0<count<=MAX_BYTES or not 0<=start<=size-count:
        raise ValueError('invalid approved publisher range')
    end=start+count-1
    for attempt in range(3):
        with LIMIT:
            sleep(max(0.,NEXT-monotonic()))
            NEXT=monotonic()+.58
        try:
            base=SOURCE+name
            req=Request(f'{base}?download=1&qarc_range={start}-{end}',
                        headers={'Range':f'bytes={start}-{end}','User-Agent':'QARC research data preflight/1.0'})
            with urlopen(req,timeout=16) as response:
                if response.status!=206 or response.headers.get('Content-Range')!=f'bytes {start}-{end}/{size}':
                    raise OSError(f'incorrect ranged response: {response.status}')
                raw=response.read(count+1)
            if len(raw)!=count:
                raise OSError(f'truncated range: {len(raw)}/{count}')
            events.append(dict(volume=name,start=start,end=end,n=count,http=206))
            return raw
        except (HTTPError,URLError,TimeoutError,OSError,IncompleteRead) as err:
            code=getattr(err,'code',None)
            events.append(dict(volume=name,start=start,end=end,http=code,error=str(err)))
            if code in (401,403,404,410) or attempt==2:
                raise OSError(f'{name}: {err}') from err
            with LIMIT:
                delay=err.headers.get('Retry-After','') if code==429 else ''
                NEXT=max(NEXT,monotonic()+(float(delay) if delay.isdecimal() else 2*(attempt+1)))


def catalog(archive_path):
    raw=archive_path.read_bytes()
    at=0
    entries={}
    while at<len(raw):
        values=struct.unpack_from('<4s6H3I5H2I',raw,at)
        if values[0]!=b'PK\x01\x02':
            raise ValueError('invalid official central directory')
        nl,xl,cl=values[10:13]
        name=raw[at+46:at+46+nl].decode('utf8').rsplit('/',1)[-1]
        if name.endswith('.wav'):
            if not name[:-4].isdecimal() or name[:-4] in entries:
                raise ValueError('invalid archive key')
            entries[name[:-4]]=values
        at+=46+nl+xl+cl
    return entries


def grab(key,fields,names,sizes,events):
    def get(disk,offset,count):
        while offset>=sizes[disk]:
            offset-=sizes[disk]
            disk+=1
        n=min(count,sizes[disk]-offset,1024**2)
        first=ranges(names[disk],offset,n,sizes[disk],events)
        return first if count==n else first+get(disk,offset+n,count-n)

    disk,offset=fields[13],fields[16]
    raw_head=get(disk,offset,30)
    local=struct.unpack('<4s5H3I2H',raw_head)
    if local[0]!=b'PK\x03\x04' or local[3]!=fields[4] or not 0<fields[8]<=MAX_BYTES or not 0<fields[9]<=MAX_BYTES:
        raise ValueError('invalid member size or header')
    # The official central index supplies the name; the local size protects exact member bounds.
    packed=get(disk,offset+30+local[-2]+local[-1],fields[8])
    if fields[4]==0:
        raw=packed
    elif fields[4]==8:
        comp=zlib.decompressobj(-15)
        raw=comp.decompress(packed,fields[9]+1)
        if not comp.eof:
            raise ValueError('incomplete member stream')
    else:
        raise ValueError('unsupported ZIP audio codec')
    if len(raw)!=fields[9] or zlib.crc32(raw)!=fields[7]:
        raise ValueError('WAV member failed official CRC or size')
    return raw


def preparation(assets, parent):
    pre=assets/'QARC-NEXT-009-followup'
    previous=load(evidence('009-followup')/'audio-admission.json')
    manifest=pre/'fsd-metadata-reserve.json'
    if digest(manifest)!=previous['local_reserve_manifest_sha256']:
        raise ValueError('eval reserve has changed')
    eval_ids=load(manifest)['reserve_ids']
    roots=assets/'QARC-NEXT-004/external'
    sources=load(evidence('009')/'fsd-metadata-audit.json')['release_sha256']
    for name in ('ground','metadata','ontology-pinned'):
        if digest(roots/name)!=sources[name]:
            raise ValueError('official FSD metadata changed')
    with ZipFile(roots/'ground') as f:
        gt={part:records(f,part) for part in ('dev','eval')}
    with ZipFile(roots/'metadata') as f:
        metadata={part:json.loads(f.read(f'FSD50K.metadata/{part}_clips_info_FSD50K.json'))
                  for part in ('dev','eval')}
        direct={part:{r['fname']:covered_labels(r) for r in csv.DictReader(
            f.read(f'FSD50K.metadata/collection/collection_{part}.csv').decode().splitlines())}
                for part in ('dev','eval')}
    prior=set((RUNS/'QARC-NEXT-004/fsd-samples.txt').read_text().split())
    audio5=assets/'QARC-NEXT-005'
    for version in ('audio','audio-retry'):
        prev=audio5/version
        if prev.exists():
            for d in ('wav-fit','wav-analysis'):
                prior.update(p.stem for p in (prev/d).glob('*.wav'))
            for f in prev.glob('*fail*.json'):
                def ids(value):
                    if isinstance(value,dict):
                        return ({str(value['id'])} if 'id' in value else set()).union(*(ids(x) for x in value.values()))
                    if isinstance(value,list):
                        return set().union(*(ids(x) for x in value))
                    return set()
                prior.update(ids(load(f)))
    for name in ('audio-retry-fit-media.json','audio-retry-analysis-media.json','audio-fit-media.json'):
        prior.update(str(r['id']) for r in load(evidence('005')/name)['rows'])
    used={family(info)[0] for values in metadata.values() for key,info in values.items() if key in prior}
    eval_uploaders={family(info)[0] for info in metadata['eval'].values()}
    released={e['key']:e['size'] for e in load(roots/'fsdrecord')['files']}
    ontology=load(roots/'ontology-pinned')
    music={'/m/04rlf'}
    while new:={b for r in ontology if r['id'] in music for b in r['child_ids']}-music:
        music.update(new)
    # Additional rejection is fixed by phrases before media or model outcomes.
    reject=re.compile(r'mu[sz]ic|orchestr|anthem|soundtrack|karaoke|backing\s+track|soundfont|singing|song|voice|vocals|speech|\.mid\b|sample\s+pack',re.I)
    axis=set(previous['candidate_mids'])
    catalogs={}
    for part in ('dev','eval'):
        file=pre/f'FSD50K.{part}_audio.zip.central-directory.bin'
        if digest(file)!=previous['archive_directory_receipts'][part]['central_directory_sha256']:
            raise ValueError('official archive digest changed')
        catalogs[part]=catalog(file)
    eval_hash=set(catalogs['eval'][k][7:10:2] for k in eval_ids)
    fit=[]
    eval_chosen=[]
    exclusion=Counter()
    for part,keys in (('eval',eval_ids),('dev',gt['dev'])):
        for key in keys:
            row=gt[part][key]
            info=metadata[part][key]
            author,title=family(info)
            vals=covered_labels(row)
            text=' '.join((info['title'],info['description'],' '.join(info['tags']),row['labels'].replace('_',' ')))
            fields=catalogs[part].get(key)
            if (not author or not title or '/publicdomain/zero/' not in info['license'] or not ALLOW.search(text)
                or DENY.search(text) or reject.search(text) or vals&music):
                exclusion[part+'_license_or_environment']+=1
                continue
            if not direct[part].get(key,set())&axis or not fields or not 0<fields[9]<=MAX_BYTES:
                exclusion[part+'_label_or_member']+=1
                continue
            if part=='dev' and (author in used|eval_uploaders or key in prior or fields[7:10:2] in eval_hash):
                exclusion['dev_prior_or_evaluation_group']+=1
                continue
            row=dict(id=key,part=part,uploader_group=sha256(author.encode()).hexdigest(),
                 title_group=sha256(title.encode()).hexdigest(),license=info['license'],
                 direct_mids=sorted(direct[part][key]&axis),members_crc32=fields[7],uncompressed=fields[9])
            (fit if part=='dev' else eval_chosen).append(row)
    selected=[]
    authors=set()
    for row in sorted(fit,key=lambda r:sha256(f'{BLIND_SEED}:{r["id"]}'.encode()).hexdigest()):
        if row['uploader_group'] not in authors:
            selected.append(row)
            authors.add(row['uploader_group'])
    dump(parent/'audio-pool.json',dict(fit=selected,evaluation=eval_chosen,excluded=dict(exclusion),
         fit_seed=BLIND_SEED,prior_identified=len(prior),fit_independent_uploaders=len(selected),
         eval_independent_uploaders=len(eval_chosen)))
    return selected,eval_chosen,catalogs,released


def main(assets,out,ref,limit):
    control=bound('audio-selection.json',ref)
    if control['status']!='authorized_acquisition_and_admission_only':
        raise ValueError('wrong authorized phase')
    begin=perf_counter()
    fits,evals,catalogs,released=preparation(assets,out)
    cache=out/'audio-media'
    cache.mkdir(exist_ok=True)

    def fetch(row):
        key=row['id']
        part=row['part']
        raw_path=cache/f'{key}.wav'
        receipt=cache/f'{key}.json'
        tries=[]
        if receipt.exists():
            old=load(receipt)
            if old.get('status')=='verified':
                if old['role']!=part or old['freeze']!=ref or digest(raw_path)!=old['sha256']:
                    raise ValueError('cached recording identity changed')
                return old
            tries=old['ranges']
        try:
            names=([f'FSD50K.{part}_audio.z{i:02}' for i in range(1,6 if part=='dev' else 2)]
                   +[f'FSD50K.{part}_audio.zip'])
            sizes=[released[name] for name in names]
            raw=grab(key,catalogs[part][key],names,sizes,tries)
            with wave.open(BytesIO(raw),'rb') as wav:
                rate,fmt,channels,count=wav.getframerate(),wav.getsampwidth(),wav.getnchannels(),wav.getnframes()
                pcm=wav.readframes(count)
            if not 8000<=rate<=192000 or fmt!=2 or channels!=1 or not .3<=count/rate<=30.1 or len(pcm)!=count*2 or not any(pcm):
                raise ValueError('rejected WAV format, length or empty data')
            tmp=raw_path.with_suffix('.part')
            tmp.write_bytes(raw)
            tmp.replace(raw_path)
            rec=dict(id=key,role=part,freeze=ref,status='verified',sha256=sha256(raw).hexdigest(),
                     pcm_sha256=sha256(pcm).hexdigest(),rate=rate,seconds=count/rate,ranges=tries)
        except (HTTPError,URLError,OSError,ValueError,EOFError,wave.Error,zlib.error) as err:
            rec=dict(id=key,role=part,freeze=ref,status='rejected_or_unavailable',reason=str(err),ranges=tries)
        dump(receipt,rec)
        return rec

    if limit==0:
        print(f'metadata deterministic cohorts: {len(fits)} fit candidates and {len(evals)} evaluation groups')
        return
    # Interleave pools so evaluation cannot starve independent fit, even on a slow source.
    from itertools import zip_longest
    items=[r for pair in zip_longest(fits[:min(130,limit)],evals[:limit]) for r in pair if r]
    counts=Counter()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for j,result in enumerate(pool.map(fetch,items),start=1):
            counts[(result['role'],result['status'])]+=1
            if j%10==0 or j==len(items):
                print(f'Audio admitted bytes examined {j}/{len(items)}: {dict(counts)}',flush=True)
    dump(out/'audio-acquisition.json',dict(planned=len(items),results={f'{k}/{s}':n for (k,s),n in counts.items()},
         wall_seconds=perf_counter()-begin,freeze=ref))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('assets','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--freeze',required=True)
    p.add_argument('--limit',type=int,default=120)
    args=p.parse_args()
    main(args.assets,args.out,args.freeze,args.limit)
