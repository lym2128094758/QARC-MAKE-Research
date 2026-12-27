"""Make the restricted M5 review queue. Never write the crosswalk to Git."""
import sys, csv, json, gzip, zipfile, hashlib, time, os
from pathlib import Path
from collections import defaultdict, Counter
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parent))
from sources import A,P,HERE,digest,URL
sys.path.insert(0,str(P/'dep'))
import ijson
repo=HERE.parents[1]
base=A/'public-rebuild-v1'
coco=A/'QARC-NEXT-007B'
def ev(n):return HERE.parent/('QARC-NEXT-'+n)/'evidence'
def read(path):return json.loads(path.read_bytes())
def rows(path):
    with gzip.open(path) as f:yield from map(json.loads,f)
def table(path):
    with path.open(encoding='utf-8-sig',newline='') as f:yield from csv.DictReader(f)
def write(path,records):
    with path.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader();w.writerows(records)
def official(oid):
    index=defaultdict(lambda:defaultdict(list))
    hits={}
    for k in ['oi4base']+[n for n in URL if n!='lvis']:
        file=base/'papers/validation-annotations-human-imagelabels-boxable.csv' if k=='oi4base' else P/(k+'.csv')
        ids=set();nrows=0
        for r in table(file):
            iid=r.get('ImageID') or r.get('ImageId')
            if iid not in oid:continue
            ids.add(iid);nrows+=1
            label=r.get('LabelName') or r.get('Label')
            if 'human' in k or k=='oi4base':
                assert r['Source'] in ('verification','crowdsource-verification')
                value='+' if float(r['Confidence'])==1 else '-' if float(r['Confidence'])==0 else '?'
            elif k.endswith('point'): value='point:'+r['EstimatedYesNo']
            elif k.endswith('box'):value='+' if float(r['Confidence'])==1 else '?'
            else:value='+'
            index[iid,label][k].append(value)
        hits[k]=dict(images=len(ids),rows=nrows)
    return index,hits
def LVIS(ids):
    pos=defaultdict(set); neg={}; cats={}
    with zipfile.ZipFile(P/'lvis.zip') as f, f.open('lvis_v1_val.json') as stream:
        for prefix,_,v in ijson.parse(stream):
            if prefix in ('images.item','categories.item','annotations.item') and _=='start_map':
                typ=prefix.split('.')[0]
                if typ=='annotations':iid=cat=None
                else:item={}
            elif prefix=='annotations.item.image_id':iid=int(v)
            elif prefix=='annotations.item.category_id':cat=int(v)
            elif prefix=='annotations.item' and _=='end_map':
                if iid in ids:pos[iid].add(cat)
            elif prefix in ('images.item.id','images.item.coco_url','categories.item.id','categories.item.name'):
                item[prefix.split('.')[-1]]=v
            elif prefix=='images.item.neg_category_ids.item': item.setdefault('neg',[]).append(v)
            elif prefix=='categories.item' and _=='end_map':cats[item['id']]=item['name']
            elif prefix=='images.item' and _=='end_map' and item['id'] in ids:
                assert item['coco_url'].endswith('/val2017/%012d.jpg'%item['id'])
                neg[item['id']]=set(item.get('neg',[]))
    return pos,neg,cats
def taxonomy():
    with (base/'papers/class-descriptions-boxable.csv').open(encoding='utf8') as f:names=dict(csv.reader(f))
    names['/m/0bl9f']='Entity'
    old=(ev('002')/'mid-order.txt').read_text().splitlines()
    common=sorted(set(old)-set(read(ev('009')/'supervised-assets.json')['missing_mids']))
    G=read(ev('007B')/'graph.json')
    nodes=G['nodes'];labels=[n['id'] for n in nodes]
    names.update({n['id']:n['label'] for n in nodes})
    graph=defaultdict(set)
    def walk(n):
        for c in n.get('Subcategory',[]):graph[c['LabelName']].add(n['LabelName']);walk(c)
    walk(read(base/'papers/bbox_labels_600_hierarchy.json'))
    for e in G['edges']:graph[e['child']].add(e['parent'])
    return names,dict(common=common,old=old,coco=labels),graph,nodes
def recover():
    t=time.monotonic()
    sig={}
    for k in URL:
        receipt=[json.loads(s) for s in (HERE/f'fetch-{k}.jsonl').read_text().splitlines() if json.loads(s)['accepted']][-1]
        source=P/(k+('.zip' if k=='lvis' else '.csv'))
        assert digest(source)==receipt['sha256'];sig[k]=receipt['sha256']
    items=list(table(P/'blind.csv'))
    assert len(items)==38 and len({(r['dataset'],r['u'],r['q']) for r in items})==38
    assert Counter(r['dataset'] for r in items)==dict(old=5,common=11,coco=22)
    assert len({(r['dataset'],r['u']) for r in items})==22
    names,axes,graph,nodes=taxonomy()
    def paths(n,ds):
        parents=sorted(graph[n].intersection(axes[ds]))
        return [a+[n] for m in parents for a in paths(m,ds)] if parents else [[n]]
    original={}; seen=Counter(); identity={}
    for fname,h in read(HERE.parent/'QARC-NEXT-014/PLAN.json')['archive_sha256'].items():
        if 'LONG-001' in fname:continue
        assert digest(repo/fname)==h
        ds='common' if 'common' in fname else Path(fname).name.split('-')[0]
        for r in rows(repo/fname):
            u=hashlib.sha256(f'QARC-LONG-001:{ds}:{r["id"]}'.encode()).hexdigest()[:20]
            assert identity.setdefault((ds,u),r['id'])==r['id']
            for j in r.get('query',r.get('q')):
                label=r['labels'][str(j)];key=(ds,u,j)
                assert original.setdefault(key,label)==label
                seen[key]+=1
    oi={r['ImageID']:r for r in table(ev('002')/'images.csv')}
    cm={r['id']:r for r in rows(ev('007B')/'cohort.jsonl.gz') if r['role']=='analysis'}
    ca={r['id']:r for r in rows(ev('007B')/'image-annotation-areas.jsonl.gz') if r['role']=='analysis'}
    oids={identity[r['dataset'],r['u']] for r in items if r['dataset']!='coco'}
    cids={int(identity['coco',r['u']]) for r in items if r['dataset']=='coco'}
    stats=dict(axis_images=22,slots=38,oi_images=len(oids),coco_images=len(cids))
    ann,hits=official(oids);stats['oi_validation_rows']=hits
    ins=defaultdict(set)
    zipfile17=coco/'source/annotations_trainval2017.zip';sig['coco17']=digest(zipfile17)
    with zipfile.ZipFile(zipfile17) as f:
        data=json.loads(f.read('annotations/instances_val2017.json'))
        for it in data['annotations']:
            if it['image_id'] in cids and it['area']>0:ins[it['image_id']].add(it['category_id'])
        im={a['id']:a['file_name'] for a in data['images']}
        del data
    pos,neg,cats=LVIS(cids);stats['lvis_images_matched']=len(neg)
    equiv={'carrot':217,'dining table':367,'frisbee':474,'oven':739,'sandwich':912}
    assert all(cats[q].replace('_',' ')==lab for lab,q in equiv.items())
    all_rows=[];public=[];truth=[]
    for r in items:
        ds,u,j=r['dataset'],r['u'],int(r['q'])
        iid=identity[ds,u];mid=axes[ds][j];label=names[mid]
        status=original[ds,u,j];assert status in (-1,'unknown','unannotated','ancestor_implied')
        witness=[];direct=set();derived=set();matched=[]
        if ds=='coco':
            ii=int(iid);src=cm[iid];assert im[ii]==iid+'.jpg'
            file=coco/'media/jpg'/im[ii]
            mask=coco/'media/png'/(iid+'.png')
            assert digest(mask)==src['mask_sha256']
            with Image.open(mask) as pic:
                area={str(k+1):n for n,k in pic.getcolors() if k!=255}
                assert area==ca[iid]['direct_present_area']
            q=nodes[j]['label_id']
            if q in ins[ii]:direct.add(1);witness.append('COCO17 instance+')
            if str(q) in area:direct.add(1);witness.append('COCO-Stuff pixel+')
            for child in nodes:
                cid=child['label_id']
                if mid in graph[child['id']] and (cid in ins[ii] or str(cid) in area):derived.add(child['id'])
            if ii in neg:
                matched=['LVIS-v1']
                lv=equiv.get(label)
                if lv in pos[ii]:direct.add(1);witness.append('LVIS +')
                if lv in neg[ii]:direct.add(0);witness.append('LVIS -')
                if label in ('sports ball','tie'):
                    partial=({41,57,62,71,142,466,808,980,983,1078,1147} if label=='sports ball' else {716,138,123})
                    if partial&(pos[ii]|neg[ii]):witness.append('LVIS partial scope only')
            version='COCO 2017 val + COCO-Stuff 164K'
            origins='COCO-Stuff indexed PNG, instances_val2017, LVIS v1'
        else:
            file=base/'images'/(iid+'.jpg');src=oi[iid]
            for k,vals in ann[iid,mid].items():
                witness.append(k+' '+','.join(sorted(set(vals))))
                if '+' in vals:direct.add(1)
                if '-' in vals:direct.add(0)
            for child in axes[ds]:
                if child!=mid and any(mid in pp for pp in paths(child,ds)) and any('+' in x for x in ann[iid,child].values()):derived.add(child)
            version='Open Images V4 validation'
            origins='Official V4 human + bbox, V5 human + bbox + segmentation, V7 human + point'
        assert digest(file)==src['sha256']
        if len(direct)>1 or (0 in direct and derived):decision='AMBIGUOUS'
        elif direct:decision='DIRECT_POSITIVE' if 1 in direct else 'EXPLICIT_NEGATIVE'
        elif derived:decision='ANCESTOR_DERIVED'
        elif witness:decision='UNRESOLVED'
        else:decision='UNANNOTATED'
        code={'DIRECT_POSITIVE':1,'EXPLICIT_NEGATIVE':0}.get(decision,'')
        truth.append(dict(dataset=ds,u=u,q=j,label=code))
        token=hashlib.sha256(f'BLIND-033:{version}:{iid}:{mid}'.encode()).hexdigest()[:24]
        public.append(dict(dataset=ds,reason=str(status),outcome=decision,source_hits='|'.join(witness),derived_children=len(derived)))
        all_rows.append(dict(dataset=ds,u=u,q=j,token=token,image_id=iid,mid=mid,name=label,version=version,
            chains=[' > '.join(names[k] for k in p) for p in paths(mid,ds)],file=str(file),sha256=src['sha256'],
            original_source=origins,reason=str(status),status=decision,direct_label=code,observations=witness,
            implied_by=sorted(derived),linked_sources=matched,contracts=seen[ds,u,j]))
    (P/'crosswalk.json').write_text(json.dumps(all_rows,ensure_ascii=False,indent=2),encoding='utf8')
    write(P/'official.csv',truth)
    write(HERE/'source-checks.csv',sorted(public,key=lambda x:repr(x)))
    stats.update(distinct_image_concepts=len({r['token'] for r in all_rows}),counts=Counter(x['status'] for x in all_rows),by_axis={d:Counter(x['status'] for x in all_rows if x['dataset']==d) for d in axes},source_digest=sig)
    print(json.dumps(stats,ensure_ascii=False),flush=True)
    (HERE/'coverage.json').write_text(json.dumps(stats,indent=2)+'\n',encoding='utf8')
    print('wall_seconds',round(time.monotonic()-t,3))
if __name__=='__main__':recover()
