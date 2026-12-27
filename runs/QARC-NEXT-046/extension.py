"""Test the sufficient certificate for exact lower shadow and uniform minimax at k>4."""
from collections import Counter,defaultdict
from pathlib import Path
from math import comb
import gzip,csv,json,io,sys
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H))
from frontier import paths,digest,S
if not __debug__:raise RuntimeError('enable assertions')
R=H.parent
t=S//5
eps=S//10

def go():
    groups=defaultdict(Counter)
    inputs={}
    for name in ['045','050']:
        src=R/('QARC-NEXT-'+name)
        data=R/'QARC-NEXT-051'/(name+'-marginal.csv')
        inputs[name]=[digest(p) for p in [src/'graphs.json',src/'contracts.gz',data]]
        with data.open(encoding='utf8') as f:
            D={(int(r['index']),int(r['k']),int(r['b'])):r for r in csv.DictReader(f)}
        g=json.loads((src/'graphs.json').read_bytes())
        closure={d:paths(len(a),e) for d,(a,e) in g.items()}
        for i,v in enumerate(map(json.loads,gzip.open(src/'contracts.gz'))):
            axis=g[v['axis']][0];s=v['s']
            rank=sorted(range(len(s)),key=lambda j:(-s[j],axis[j]))
            G=[({x,y},s[y]-s[x]-eps*h) for x,y,h in closure[v['axis']] if s[y]-s[x]>eps*h]
            assert all(x<=2*t for e,x in G)
            for k in [5,8,16,32]:
                q=set(rank[:k])
                M=set().union(*(e&q for e,x in G if x>t and len(e&q)==1))
                strong=[e for e,x in G if e<=q and x>t]
                simple=all(e<=M for e in strong)
                h=all(e&M for e,x in G if e<=q) and simple
                m=int(D[i,k,0]['r'])
                unique=int(D[i,k,0]['upper'])==1
                complete=simple and unique
                assert not h or (complete and m==len(M))
                for b in range(4):
                    row=D.pop((i,k,b))
                    assert row['key']==v['key'] and row['cohort']==v['group']
                    r=int(row['r']);win=int(row['improve'])
                    if simple:assert r==max(0,m-b)
                    if complete:
                        assert int(row['lower'])==int(row['upper'])==comb(m,r)
                        expected=2*r*(1-r/m)/k if m else 0
                        assert not win and abs(float(row['minimax_norm'])-expected)<1e-7
                    for group in ['ALL',v['group']]:
                        groups[group,k,b].update(n=1,shadow_cert=int(simple),uniform_cert=int(complete),forced_only=int(h),
                            has_strong=int(bool(strong)),improve=win,improve_and_shadow=int(win and simple),
                            improve_nonunique_base=int(win and not unique),strictly_below_shadow=int(r<max(0,m-b)))
        assert not D
    buf=io.StringIO(newline='')
    w=csv.DictWriter(buf,['group','k','b',*next(iter(groups.values()))],lineterminator='\n');w.writeheader()
    for (g,k,b),x in sorted(groups.items()):w.writerow(dict(group=g,k=k,b=b,**x))
    p=H/'extension.csv';h=H/'extension-inputs.json'
    if '--check' in sys.argv:
        assert p.read_text(encoding='utf8')==buf.getvalue() and json.loads(h.read_bytes())==inputs
    else:
        p.write_bytes(buf.getvalue().encode())
        h.write_bytes((json.dumps(inputs,indent=1)+'\n').encode())
    print('PASS: grouped certificate check, k>4')
if __name__=='__main__':go()
