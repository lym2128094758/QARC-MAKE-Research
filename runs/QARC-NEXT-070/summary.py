from pathlib import Path
import csv,json,hashlib
from fractions import Fraction as F
H=Path(__file__).resolve().parent
with (H/'classes.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow('n r scope universe all optimal strict constant unequal_optimal optimal_pct strict_pct constant_pct unequal_optimal_pct largest_gain_over_n smallest_failure_m seconds process_peak_bytes'.split())
 for p in sorted(H.glob('n*r*.json')):
  x=json.loads(p.read_bytes());data=p.with_suffix('.jsonl').read_bytes().replace(b'\r\n',b'\n')
  assert x['sha256'] in {hashlib.sha256(v).hexdigest() for v in (data,data.replace(b'\n',b'\r\n'))}
  rows=list(map(json.loads,data.splitlines()))
  assert max((F(t['u'])-F(t['hi']))/x['n'] for t in rows)==F(x['max_gap'])
  for scope in ['types','labelled']:
   if x[scope] is None:continue
   a,b,c,d=x[scope];assert b==c+d
   assert a==sum(t['weight'] if scope=='labelled' else 1 for t in rows)
   w.writerow([x['n'],x['r'],scope if not x['sample'] else 'sample-dedup',x['candidates'],a,b,a-b,c,d,*[round(100*v/a,6) for v in (b,a-b,c,d)],x['max_gap'],len(x['smallest_failure'] or []) or '',x['seconds'],x['peak']])
print('PASS')

