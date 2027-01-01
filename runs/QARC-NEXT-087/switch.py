"""All adjacent budget comparisons with fixed-vector and fixed-k pairing."""
from pathlib import Path
from fractions import Fraction as F
import csv,json,collections,itertools
H=Path(__file__).resolve().parent
def main():
    z=list(csv.DictReader((H.parent/'QARC-NEXT-075/rows.csv').open()));out=[];counter=collections.Counter()
    for key,grp in itertools.groupby(z,key=lambda r:(r['ref'],r['k'])):
        rows=list(grp);assert [int(r['b']) for r in rows]==list(range(4))
        pat=''.join('S' if F(r['gap']) else 'U' for r in rows);counter[pat]+=1
        families=[list(map(int,r['game'].split(':')[1].split('.'))) for r in rows]
        for i,(a,b) in enumerate(zip(families,families[1:])):
            old,new=rows[i:i+2];r,t=[int(x['r']) for x in (old,new)]
            assert (r==t==0) or t<r
            out.append(dict(ref=key[0],k=key[1],model=old['model'],cohort=old['cohort'],pattern=pat,b=i,
                drop=r-t,switched=int(pat[i]!=pat[i+1]),old_opt=old['optimal'],new_opt=new['optimal'],
                change=str(F(new['optimal'])-F(old['optimal'])),
                new_without_superset=sum(not any(x&y==y for x in a) for y in b),
                old_without_subset=sum(not any(x&y==y for y in b) for x in a)))
    with (H/'switches.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
    print('pairs',len(out),'patterns',counter,'switches',sum(x['switched'] for x in out))
    print('drop',collections.Counter(x['drop'] for x in out),'change',collections.Counter((F(x['change'])>0)-(F(x['change'])<0) for x in out))
    for k in ['new_without_superset','old_without_subset']:
        bad=[x for x in out if x[k]];print(k,len(bad),bad[:1])
    for k in ['5','6']:print(k,collections.Counter(r['pattern'] for r in out if r['k']==k and r['b']==0))
if __name__=='__main__':main()
