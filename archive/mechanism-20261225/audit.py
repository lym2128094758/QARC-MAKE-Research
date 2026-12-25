"""Read-only comparison of matched synthetic runs. Run from this directory."""
import gzip, json, statistics, subprocess, sys
from pathlib import Path

def read(name):
    return json.loads(Path('evidence', name).read_bytes())

def cases(platform):
    with gzip.open('evidence/'+platform+'-cases.jsonl.gz', 'rt', encoding='utf8') as f:
        return [json.loads(line) for line in f]

def differences(x,y):
    if x == y:
        return set()
    if isinstance(x,dict) and isinstance(y,dict) and x.keys()==y.keys():
        return {k+'.'+f for k in x for f in differences(x[k], y[k])}
    return {''}

a,b=cases('windows'),cases('linux')
s=read('windows-summary.json')
assert len(a)==len(b)==s['cases'] and s['failed']==0
assert s['stats']==read('linux-summary.json')['stats']
n=diff=changed=0
for x,y in zip(a,b):
    assert all(x[k]==y[k] for k in ('seed','case','family','input','deltas','status'))
    fields=differences(x,y)
    assert not any(f.endswith(('.value.','.status.')) for f in fields)
    diff+=int(bool(fields))
    u,v=(w['result']['withdrawal'] for w in (x,y))
    assert set(u)==set(v)
    n+=len(u)
    changed+=sum(u[k]['milp']['withdrawn']!=v[k]['milp']['withdrawn'] for k in u)
rows=read('timings.json')['rows']
for row in rows:
    for timing in row['timings'].values():
        assert abs(statistics.median(timing['milliseconds'])-timing['median_ms'])<1e-7
grid=subprocess.check_output([sys.executable,'-B','grid.py'],text=True).split()
assert grid==['3456','0']
print(json.dumps(dict(input_cases=len(a),different_records=diff,budgets=n,
                      milp_different_withdrawals=changed,grid_cases=int(grid[0]),
                      grid_mismatches=int(grid[1]),timing_groups=len(rows)),indent=2))
