"""Audit supplementary direct evidence beyond the 38-slot analysis, separately.
No results here enter NEXT-031. Never publish local per-image joins.
"""
from pathlib import Path
import sys, csv, json, gzip, hashlib, time, collections, zipfile
sys.path.insert(0,str(Path(__file__).resolve().parent))
from recover import ev,read,table,rows,write,official,taxonomy,LVIS,base,coco,P,HERE,repo,digest
def run():
    t=time.monotonic()
    names,axes,graph,nodes=taxonomy()
    original={};queries=[];who={};scopes=collections.defaultdict(set)
    for f,h in read(HERE.parent/'QARC-NEXT-014/PLAN.json')['archive_sha256'].items():
        if 'LONG-001' in f:continue
        assert digest(repo/f)==h
        ds='common' if 'common' in f else Path(f).name.split('-')[0]
        for r in rows(repo/f):
            u=hashlib.sha256(f'QARC-LONG-001:{ds}:{r["id"]}'.encode()).hexdigest()[:20]
            who[ds,u]=r['id']
            for j in r.get('query',r.get('q')):
                key=(ds,u,j);raw=r['labels'][str(j)]
                assert original.setdefault(key,raw)==raw
    for r in rows(ev('014')/'per-contract.jsonl.gz'):
        for j,q in enumerate(r['q']):
            key=r['dataset'],r['u'],q
            assert key in original
            if r['labels'][j]!=-1:continue
            scopes[key].add('all')
            a=(r['deterministic']['exact']>>j)&1
            for name in ('lowest','violation','random50'):
                n=r['retained_in_random_draws'][j] if name=='random50' else 50*((r['deterministic'][name]>>j)&1)
                if 50*a!=n:scopes[key].add(name)
    oid={who[d,u] for d,u,q in scopes if d!='coco'}
    cid={int(who[d,u]) for d,u,q in scopes if d=='coco'}
    assert len(scopes)==1104
    oi={r['ImageID']:r for r in table(ev('002')/'images.csv')}
    cm={r['id']:r for r in rows(ev('007B')/'cohort.jsonl.gz') if r['role']=='analysis'}
    for iid in oid:assert digest(base/'images'/(iid+'.jpg'))==oi[iid]['sha256']
    for ii in cid:
        iid=f'{ii:012d}'
        assert digest(coco/'media/jpg'/(iid+'.jpg'))==cm[iid]['sha256']
    ann,hits=official(oid)
    alias=[]
    for v in (5,7):
        with (P/f'oi{v}names.csv').open(encoding='utf8') as f:alias.append(dict(csv.reader(f)))
    extra_v5=collections.defaultdict(set)
    for rec in table(P/'oi5fullhuman.csv'):
        if rec['ImageID'] not in oid:continue
        assert rec['Source'] in ('verification','crowdsource-verification')
        extra_v5[rec['ImageID'],rec['LabelName']].add(int(float(rec['Confidence'])))
    ins=collections.defaultdict(set)
    with zipfile.ZipFile(coco/'source/annotations_trainval2017.zip') as f:
        data=json.loads(f.read('annotations/instances_val2017.json'))
        idx={n['id']:n['name'] for n in data['categories']}
        for it in data['annotations']:
            if it['image_id'] in cid and it['area']>0:ins[it['image_id']].add(it['category_id'])
        del data
    pos,neg,cats=LVIS(cid)
    names_lvis={n.replace('_',' '):k for k,n in cats.items()}
    direct_matches={'carrot','dining table','frisbee','oven','sandwich','napkin','pizza'}
    # Exact terms only after checking definition. Other overlaps flagged locally for review.
    links=[];review=[];tally=collections.Counter()
    for key,groups in scopes.items():
        d,u,q=key;iid=who[d,u];mid=axes[d][q];name=names[mid]
        terms=set();src=[];weak=[]
        if d!='coco':
            for typ,signs in ann[iid,mid].items():
                if '+' in signs or '-' in signs:
                    terms.update(1 if s=='+' else 0 for s in signs if s in ('+','-'));src.append(typ)
                if 'point:yes' in signs:weak.append('point_yes')
            if extra_v5[iid,mid]:
                terms.update(extra_v5[iid,mid]);src.append('oi5fullhuman')
            if terms and any(axis.get(mid)!=name for axis in alias):
                terms.clear();weak.append('AMBIGUOUS_name')
        else:
            ii=int(iid);lab=nodes[q]['label_id']
            if lab in ins[ii]:
                assert idx[lab]==name
                terms.add(1);src.append('instances')
            lv=names_lvis.get(name)
            if lv and (lv in pos[ii] or lv in neg.get(ii,set())):
                if name in direct_matches:terms.add(int(lv in pos[ii]));src.append('lvis')
                else:weak.append('LVIS_scope_check')
        label=next(iter(terms)) if len(terms)==1 else ''
        if len(terms)>1:weak.append('AMBIGUOUS')
        if weak:tally.update(weak)
        row=dict(dataset=d,u=u,q=q,label=label,sources='|'.join(sorted(src)),auxiliary='|'.join(sorted(weak)),groups='|'.join(sorted(groups)))
        links.append(row)
        if weak:review.append(dict(**row,concept=name))
    write(P/'all-official.csv',links)
    write(P/'extended.csv',[{k:r[k] for k in ('dataset','u','q','label')} for r in links])
    if review:write(P/'all-review.csv',review)
    out={'oi_images':len(oid),'coco_images':len(cid),'lvis_linked':len(neg),'sensitivity_flags':dict(tally),'summary':{}}
    prior={(d['dataset'],d['u'],int(d['q'])):d['label'] for d in table(P/'official.csv')}
    assert len(prior)==38
    for name in ['all','violation','lowest','random50']:
        part=[r for r in links if name in r['groups'].split('|')]
        key=lambda r:(r['dataset'],r['u'],r['q'])
        if name=='violation':assert all(prior[key(r)]==str(r['label']) for r in part)
        out['summary'][name]=dict(slots=len(part),resolved=sum(r['label']!='' for r in part),positive=sum(r['label']==1 for r in part),negative=sum(r['label']==0 for r in part),unique_resolved=len({(who[r['dataset'],r['u']],axes[r['dataset']][r['q']]) for r in part if r['label']!=''}))
    (HERE/'extension.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out),round(time.monotonic()-t,3))
if __name__=='__main__':run()
