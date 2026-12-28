"""No LP, no import of the generating implementation."""
import json,csv,hashlib
from fractions import Fraction as F
from pathlib import Path
from math import lcm
H=Path(__file__).resolve().parent
if not __debug__:raise RuntimeError
def audit(d):
    a,b,k,A=d['a'],d['b'],d['k'],d['A']
    p=list(map(F,d['p']));q={int(i):F(x) for i,x in d['q'].items()}
    assert len(A)==len(p)==len(set(A)) and sum(p)==sum(q.values())==1 and min(p+list(q.values()))>=0
    scale=lcm(*(x.denominator for x in p))
    P=[int(x*scale) for x in p]
    known={int(i):v for i,v in d['known'].items()}
    seen=set();L=[F(0)]*len(A);U=W=-1;cnt=0
    for y in range(1<<k):
        if any(y>>i&1!=z for i,z in known.items()):continue
        if sum((y>>i&1)<(y>>j&1) for i,j in d['edges'])>d['allow']:continue
        for c in range(1<<k if d['interval'] else 1):
            # Only one of the two costs is active for a fixed truth. c encodes the active
            # endpoint per coordinate, not an action and not a reconstructed comparator.
            cost=[(a[i] if y>>i&1 else b[i])//(1+(c>>i&1)) for i in range(k)]
            loss=[sum(z for i,z in enumerate(cost) if (x>>i&1)==(y>>i&1)) for x in A]
            mn=min(loss);reg=[z-mn for z in loss];cnt+=1
            U=max(U,sum(i*j for i,j in zip(P,reg)));W=max(W,sum(reg))
            for code in q:
                cy=code%(1<<k);j=code>>k
                if cy!=y or (d['interval'] and (j not in A or c!=((~(j^y))&((1<<k)-1)))):continue
                assert j==0 or d['interval']
                seen.add(code)
                L=[v+z*q[code] for v,z in zip(L,reg)]
    assert seen==set(q) and F(U,scale*k)==min(L)/k==F(d['v']) and F(W,len(A)*k)==F(d['u'])
    return cnt

def main():
    for p,h in json.loads((H/'summary.json').read_text())['sha'].items():
        assert hashlib.sha256((H/p).read_bytes().replace(b'\r\n',b'\n')).hexdigest()==h
    data={};cnt=0
    for line in (H/'events.jsonl').read_text().splitlines():
        d=json.loads(line);cnt+=audit(d);data[d['case']]=d
    for row in csv.DictReader((H/'query.csv').open()):
        s='five/'+row['index']+'/'
        answers=[max(F(data[s+str(i)+':'+str(y)]['v']) for y in [0,1]) for i in range(5)]
        assert min(answers)+F(row['guaranteed_gain'])==F(data[s+'base']['v'])
        assert [i for i,v in enumerate(answers) if v==min(answers)]==list(map(int,row['best'].split()))
    for fake in [{'u':'0'},{'v':'1'},{'p':['1','0']},{'q':{'42':'1'}}]:
        try:audit(dict(data['heterogeneous/2'],**fake))
        except AssertionError:continue
        raise AssertionError('mutation accepted')
    print('PASS',len(data),'games',cnt,'admissible truth/cost columns, 4 mutations rejected')
if __name__=='__main__':main()
