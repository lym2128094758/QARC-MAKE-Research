"""Pure standard-library audit of released noisy-order and legality records."""
import json,gzip,itertools,statistics,math
from pathlib import Path
from collections import Counter
if not __debug__:raise RuntimeError('assertions required')
H=Path(__file__).resolve().parent
for ds in ['old','coco']:
    def read(name):
        with gzip.open(H/(ds+'-'+name+'.jsonl.gz'),'rb') as f:return list(map(json.loads,f))
    doc=json.loads((H/(ds+'-summary.json')).read_bytes())
    data=read('decisions');withdraw=read('withdraw')
    assert len(set(a['key'] for a in data))==len(data)==doc['sample_count']
    flags={a['key'] for a in data if a['event']}
    assert len(flags)==doc['full']['K']
    assert all(not a['legal'] or 'exact' in a['legal'] for a in data)
    assert all(('exact' in a['legal'])==('greedy' in a['legal']) for a in data)
    def check(sub,obj):
        assert obj['N']==len(sub) and obj['K']==sum(a['event'] for a in sub)
        assert all(n==sum(k in a['legal'] for a in sub) for k,n in obj['legal'].items())
    check(data,doc['full'])
    assert dict(Counter(str(y) for a in data for y in a['labels']))==doc['query_labels']
    for name,lo,hi in [('0',0,1),('1-4',1,5),('5-19',5,20),('20+',20,100000)]:
        check([a for a in data if lo<=min(a['support'])<hi],doc['minimum_other_image_positive_support'][name])
    for j in range(5):
        check([a for a in data if 4-a['labels'].count(-1)==j],doc['query_annotation_count'][str(j)])
    for b in [0,1]:
        aset=[r for r in withdraw if r['b']==b]
        assert len(aset)==len(flags) and {r['key'] for r in aset}==flags
        for a in aset:
            m=set(a['feasible_masks'])
            assert min(mask.bit_count() for mask in m)==a['exact']
            for perm,k in zip(itertools.permutations([1,2,4,8]),a['all_costs'],strict=True):
                assert k==next(j for j in range(5) if sum(perm[:j]) in m)
        t=doc['withdraw'][b]
        for k,ref in [('exact','exact'),('lowest','low'),('violation','violation'),('historical50','historical50')]:
            assert math.isclose(statistics.mean(a[ref] for a in aset),t[k])
        assert math.isclose(statistics.mean(c for a in aset for c in a['all_costs']),t['uniform24'])
        assert math.isclose(statistics.mean(c==a['exact'] for a in aset for c in a['all_costs']),t['uniform_optimal'])
    print('PASS',ds,'images',len(data),'events',len(flags),'both contracts x all orderings',len(withdraw)*24)
