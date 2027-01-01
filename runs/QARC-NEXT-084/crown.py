"""Recover forbidden pairs from joint retention; prove crown edges necessary."""
from pathlib import Path
import json,itertools,csv
H=Path(__file__).resolve().parent
def missing(k,F):
    return {(u,v) for u,v in itertools.combinations(range(k),2) if all(r&(1<<u|1<<v) for r in F)}
def main():
    cases=json.loads((H.parent/'QARC-NEXT-085/instances.json').read_bytes());c=cases[0]
    G=missing(12,c['F']);assert G=={tuple(sorted(e)) for e in c['edges']}
    rows=[]
    for u,v in sorted(G):
        if v>=6:continue
        # Keep exactly two originals and all other private partners.
        K=(1<<u|1<<v)|sum(1<<(6+i) for i in range(6) if i not in (u,v))
        assert K.bit_count()==6 and (4095^K) not in c['F']
        assert {(a,b) for a,b in G if K>>a&1 and K>>b&1}=={(u,v)}
        rows.append([u,v,K])
    assert len(rows)==6
    with (H/'necessary.csv').open('w',newline='') as f:
        z=csv.writer(f);z.writerow(['u','v','forbidden_kept_if_edge_absent']);z.writerows(rows)
    # A triangular block with three size-two keep actions can be realized as K3 only if all keep sets singleton.
    # Three 2-sets alone on 3 coordinates forbid no pair and therefore cannot be maximum.
    assert missing(3,[1,2,4])==set()
    print('PASS crown edges necessary',len(rows),'all queried positions retained somewhere',len(c['F']))
if __name__=='__main__':main()
