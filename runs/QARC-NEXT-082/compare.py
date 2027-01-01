"""Exact literature control and finite check, never reads a participant response."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import csv, sys, io
def test(d,e):
    # binary truth, actions 0/1/2. Pay d for wrong prediction or 1 for abstention.
    loss = [[0,d,1],[d,0,1]]
    follow = (0,1) if e <= F(1,2) else (1,0)
    policy = follow if d * min(e,1-e) <= 1 else (2,2)
    def risks(ab):
        return [(1-e)*loss[y][ab[y]]+e*loss[y][ab[1-y]] for y in range(2)]
    # Lower via fair prior, minimizing independently over all nine contingent pairs.
    lower=min(sum(risks(ab))/2 for ab in product(range(3),repeat=2))
    upper=max(risks(policy))
    assert lower==upper==min(1,d*min(e,1-e))
    assert max(risks((2,2)))==min(sum(risks((a,a)))/2 for a in range(3))==1
    return [d,str(e),str(lower),str(upper),''.join(map(str,policy))]
def main():
    out=io.StringIO(newline='')
    w=csv.writer(out,lineterminator='\n')
    w.writerow(['wrong_cost','flip','dual_fair','primal_worst','response_policy'])
    for d in [4,10]:
        for i in range(1001):w.writerow(test(d,F(i,1000)))
    p=Path(__file__).with_name('control.csv')
    if '--check' in sys.argv:
        assert p.read_text(encoding='utf8')==out.getvalue()
    else:p.write_bytes(out.getvalue().encode())
    print('PASS 2002 rational checks, 9 policies each; control only, no human data')
if __name__=='__main__':
    if not __debug__:raise SystemExit('assertions required')
    main()
