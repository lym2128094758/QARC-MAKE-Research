"""Rebuild the case index without merging clusters or inventing labels."""
import json,csv,io,sys
from pathlib import Path
H=Path(__file__).resolve().parent
def src(i,f):return H.parent/f'QARC-NEXT-{i:03}'/f
buf=io.StringIO()
w=csv.writer(buf,lineterminator='\n')
w.writerow(['类别','来源文件（相对runs）','序号从0起','k','预算','动作数','撤回掩码','收益下界','收益上界','结构或查询'])
for i,x in enumerate(json.loads(src(85,'instances.json').read_bytes())):
    w.writerow(['数学构造','QARC-NEXT-085/instances.json',i,len(x['q']),x['b'],len(x['F']),json.dumps(x['F']),'NA','NA',x['kind']])
def read(name):
    with src(93,name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
for d in ['visual','audio']:
    key=lambda r:(r['rank'],r['k'],r['b'])
    bounds={key(r):r for r in read(d+'-bounds.csv')}
    for x in read(d+'-rows.csv'):
        if int(x['m'])==1:continue
        b=bounds.pop(key(x))
        w.writerow([d,'QARC-NEXT-093/'+d+'-rows.csv',*key(x),x['m'],json.dumps(list(map(int,x['actions'].split('.')))),b['lower'],b['upper'],json.dumps(x['query'].split('.'))])
    assert not bounds
out=H/'cases.csv'
if '--check' in sys.argv:assert out.read_text(encoding='utf-8-sig')==buf.getvalue()
else:out.write_bytes(buf.getvalue().encode('utf8'))
print('cases',len(buf.getvalue().splitlines())-1)
