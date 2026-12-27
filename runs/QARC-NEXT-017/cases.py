"""Trace all six original records without exporting image IDs or image files."""
import csv, gzip, hashlib, json, os, sys
from pathlib import Path
H=Path(__file__).resolve().parent
R=H.parents[1]
V=H.parent/'QARC-NEXT-010'/'evidence'
F=H.parent/'QARC-NEXT-016'/'followup'
sys.path.insert(0,str(F))
from shared import pack,token,tops,Dag,EPS,SCALE,rows,sha,read,bind,np
from pairs import direct
bind()
ids,axis,edges,s,fixed,_=pack('common','vit')
g=Dag(axis,edges)
assert list(axis)==read(F.parent/'evidence/axes.json')['common']
ix={token('OI',v):j for j,v in enumerate(ids)}
assert len(ix)==len(ids)==3000
meta=next(r for r in read(V/'visual-run-index.json')['runs'] if r['dataset']=='common' and r['model']=='vit')
src=V/'common-vit-l0.raw.jsonl.gz'
assert sha(src)==meta['raw_sha256']
old={token('OI',r['id']):r for r in rows(src) if r['f']=='fixed_vit' and r['k']==4 and r['t']==1}
assert set(old)==set(ix)
assert sum(all(x in (0,1) for x in r['single']) for r in old.values())==2795
assert sum(all(x in (0,1) for x in r['single']) and r['joint']>1 for r in old.values())==121
names=Path(os.environ.get('QARC_ASSETS','E:/QARC-Research-Assets'))/'public-rebuild-v1/papers/class-descriptions-boxable.csv'
labels=dict(csv.reader(names.read_text(encoding='utf-8-sig').splitlines()))
rank=tops(fixed,axis)
pairs=[r for r in rows(F/'pair-witnesses.jsonl.gz') if r[1]=='cell-25']
assert len(pairs)==3
out=[]
def possible(vec,q,drop,release):
    # Bellman-Ford style relaxation, independent of stored path witnesses.
    lo=np.maximum(vec-SCALE//5,0); hi=np.minimum(vec+SCALE//5,SCALE)
    for i in q:
        lo[i],hi[i]=(0,SCALE) if i in release else (vec[i],vec[i])
    for _ in range(len(axis)):
        new=hi.copy()
        for a,b in g.edges:
            if (a,b)!=drop:
                new[b]=min(new[b],hi[a]+EPS)
        if np.array_equal(new,hi):
            return bool((hi>=lo).all())
        hi=new
    raise RuntimeError('cycle')
for _,_,b,a,z,key,key2,v,w in pairs:
    for parent,(_,u),edit in [(a,key,v),(z,key2,w)]:
        j=ix[u]; vec=s[j]; q=rank[j].tolist(); r=old[u]
        assert r['id']==ids[j] and q==r['q'] and r['joint']>1
        assert (parent,b) in g.edges and all(possible(vec,[i],None,{i}) for i in q)
        assert not possible(vec,q,None,set()) and not any(possible(vec,q,None,{i}) for i in q)
        allow=[i for i in q if possible(vec,q,(parent,b),{i})]
        assert edit in allow and direct(g,vec,q,SCALE//5,(parent,b))==edit
        out.append(dict(key=u,q=q,joint=r['joint'],parent=parent,child=b,edit=edit,all_feasible_single_releases=allow,
            labels={str(i):[axis[i],labels.get(axis[i],'Root')] for i in sorted({*q,parent,b,edit})}))
assert len({z['key'] for z in out})==6
print('Verified six distinct old validation keys, original endpoints and post-deletion repairs.')
for z in out: print(z['key'],z['parent'],z['child'],z['edit'],z['joint'],z['q'])
(H/'cases.json').write_text(json.dumps(dict(source_sha256=sha(src),names_sha256=sha(names),cell=25,records=out),indent=2)+'\n',encoding='utf8',newline='\n')
