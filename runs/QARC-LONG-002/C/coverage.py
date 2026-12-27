"""Query coverage on archived evaluated rows. No access to any official OI test artifact."""
from prepare import *
import gzip
R=H.parents[1]
def load(p):return json.loads(p.read_bytes())
def rows(p):
    with gzip.open(p,'rb') as f:yield from map(json.loads,f)
def form(name,axis,edges,records,source,model,fit):
    par={i:[] for i in range(len(axis))}
    for a,b in edges:par[b].append(a)
    order=graphlib.TopologicalSorter(par).static_order()
    E=[(a,b) for b in order for a in par[b]]
    gs=stats(axis,E)
    N=0;units=set();seen=set();touch=set();coqueried=set()
    for key,q in records:
        N+=1;u=tuple(sorted(q))
        units.add(key);touch.update(q);seen.add((key,u))
        coqueried.update((a,b) for a in q for b in q if a!=b)
    return dict(dataset=name,source=source,model_mapping=model,fit_units=fit,analysis_units=len(units),evaluations=N,unique_unit_sets=len(seen),query_coverage=len(touch),incident_edges=sum(a in touch or b in touch for a,b in E),coqueried_edges=len(set(E)&coqueried),**gs)
def run():
    a=R/'QARC-NEXT-016/evidence';b=R/'QARC-NEXT-010/evidence'
    axis=load(a/'axes.json');links=load(a/'edges-by-axis.json')
    info=load(b/'visual-run-index.json')
    out=[]
    for name in ['old601','common','coco']:
        records=((r['id'],r['q']) for z in info['runs'] if z['dataset']==name for r in rows(b/z['raw']) if r['status']=='evaluated' and not r.get('boundary'))
        out.append(form(name,axis[name],links[name],records,'NEXT-010 visual-run-index, evaluated non-boundaries',{'old601':'SigLIP OOF sigmoid','common':'ViT SigLIP ResNet OOF sigmoid','coco':'ViT RN50 SigLIP independent fit sigmoid'}[name],1000 if name=='coco' else '4/5 OOF'))
    ast=load(R/'QARC-LONG-001/evidence/audio.statistics.json')
    v=ast['axis'];E=[(v.index(i),v.index(j)) for i,j in ast['edges']]
    out.append(form('FSD50K',v,E,((r['group'],r['q']) for r in rows(b/'audio-l0.raw.jsonl.gz') if r['status']=='evaluated'),'NEXT-010 audio-l0 evaluated','AST independent fit sigmoid',100))
    g=load(H/'graph.json')
    out.append(form('PWN3.0',g['axis'],g['edges'],((k,q) for c,k,q,d,y in rows(H/'samples.jsonl.gz')),'C/samples all conditions','TF-IDF centroid and 5 multinomial models, standard sigmoid and native',250))
    with (H/'08_数据集结构统计.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]),lineterminator='\n');w.writeheader();w.writerows(out)
    for x in out:print(x['dataset'],x['analysis_units'],x['evaluations'],x['unique_unit_sets'],x['nodes'],x['edges'],x['multi'])
if __name__=='__main__':run()
