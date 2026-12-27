"""Mathematical unit test for the converse of the lower-shadow inclusion."""
from pathlib import Path
from itertools import product
import sys,json
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H))
from verify import direct,sets,graph4
if not __debug__:raise RuntimeError('assertions required')

def find():
    trials=0
    for n,edges in graph4():
        for scores in product(range(0,7,2),repeat=n):
            for flags in product([0,1],repeat=n):
                q=[i for i,v in enumerate(flags) if v]
                if len(q)<3:continue
                table=direct(scores,edges,q,2,6)
                for b in range(len(q)):
                    trials+=1
                    def optimum(t):
                        f=[r for r,v in table.items() if v<=t]
                        m=min(map(len,f),default=None)
                        return m,{r for r in f if len(r)==m}
                    m,old=optimum(b)
                    k,cur=optimum(b+1)
                    if m is None or k!=m-1:continue
                    shadow={r-{i} for r in old for i in r}
                    assert shadow<=cur
                    if shadow<cur:
                        return dict(scope='mathematical counterexample, no empirical observation',trials=trials,
                            n=n,edges=edges,scores=scores,scale=6,tau=2,query=q,b=b,
                            before=sets(old),shadow=sets(shadow),after=sets(cur))
if __name__=='__main__':
    ex=find()
    assert ex['n']==3 and ex['before']==[[0,2]] and ex['after']==[[0],[1],[2]]
    print(json.dumps(ex))
