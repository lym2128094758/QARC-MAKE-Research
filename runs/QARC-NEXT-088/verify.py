"""Independent from the DP, restricted LP and adjacency compilation."""
from pathlib import Path
from fractions import Fraction as F
import sys,json,csv,gzip,collections,time
H=Path(__file__).resolve().parent;R=H.parent
def check(rec,h):
    a=list(map(int,h['game'].split(':')[1].split('.')))
    assert rec['exact'] and rec['r']==int(h['r']) and (rec['ref'],rec['k'],rec['b'])==(h['ref'],int(h['k']),int(h['b']))
    assert len(set(rec['pool']))==len(rec['pool']) and set(rec['pool'])<=set(a)
    m=rec['pool'];k=rec['k']
    p,q=([F(x) for x in rec[g]] for g in ('p','q'))
    assert len(p)==len(q)==len(m) and min(p+q)>=0 and sum(p)==sum(q)==1
    dist=lambda a,w:sum((a^j).bit_count()*t for j,t in zip(m,w))/k
    hi=max(dist(i,p) for i in a);lo=min(dist(i,q) for i in a)
    assert lo==hi==F(h['optimal'])
    for low,high,aa,bb in rec['bounds']:
        assert aa in a and bb in a and F(low)<=hi<=F(high)
    assert F(low)==F(high) and dist(aa,q)==lo and dist(bb,p)==hi
    return len(a)
def main():
    if not __debug__:raise RuntimeError('assertions necessary')
    C=collections.Counter();start=time.monotonic()
    with gzip.open(H/'certificates.jsonl.gz') as f,(R/'QARC-NEXT-075/rows.csv').open() as b:
        rows=csv.DictReader(b)
        for line in f:
            rec=json.loads(line);h=next(rows);a=check(rec,h)
            C['conditions']+=1;C['positive_budget']+=rec['b']>0;C['multiple']+=a>1
            C['implicit_strictly_smaller']+=len(rec['pool'])<a
            C['max_width']=max(C['max_width'],rec['width']);C['max_states']=max(C['max_states'],rec['peak_states'])
            C['max_pool']=max(C['max_pool'],len(rec['pool']));C['max_actions']=max(C['max_actions'],a)
            C['max_rounds']=max(C['max_rounds'],len(rec['bounds']))
            C['original_total']+=a;C['pool_total']+=len(rec['pool'])
        assert next(rows,None) is None
    assert C['conditions']==7536
    print('PASS',dict(C),'seconds',time.monotonic()-start)
    rec['q'][0]='2'
    try:check(rec,h)
    except AssertionError:print('PASS tampered weight rejected')
    else:raise AssertionError('mutation escaped')
if __name__=='__main__':main()
