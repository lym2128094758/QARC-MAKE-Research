from pathlib import Path
import sys,json
R=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(R/'QARC-NEXT-073'),str(R/'QARC-NEXT-071')]
from flow import decide
from audit import check
x=json.loads((R/'QARC-NEXT-068/small.jsonl').open().readline())
def reject(tag,fun):
 try:fun()
 except (ValueError,AssertionError):print('reject',tag);return True
 print('ACCEPTED',tag);return False
d=[reject(key,lambda:check(dict(x,**{key:wrong}))) for key,wrong in [('status','strict'),('constant',False),('p',['2']),('lo','1'),('normalized','1'),('optional',2)]]
d+=[reject('self',lambda:decide(2,[(0,0),(0,1)])),reject('index',lambda:decide(3,[(-1,0),(0,1)]))]
if not all(d):raise SystemExit(1)
