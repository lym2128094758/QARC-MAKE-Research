"""Optional private cache audit. Export only aggregate hashes. No internet, training or image IDs."""
from pathlib import Path
import hashlib,json,gzip,os,sys,csv,platform
from collections import Counter,defaultdict
import numpy as np,scipy
from scipy.special import expit
D=Path(__file__).resolve().parent;R=D.parent
A=Path(os.environ.get('QARC_ASSETS','E:/QARC-Research-Assets'))
B=A/'QARC-044-055'
if not __debug__:raise RuntimeError("assertions required")
def load(p):return json.loads(p.read_bytes())
def sha(p):
    if p.suffix in (".json",".csv"):return hashlib.sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def digest(v):return hashlib.sha256(json.dumps(v,separators=(',',':')).encode()).hexdigest()
def audit():
    src={('045','historic','old601','vit'):'public-rebuild-v1/predictions/vit-full/scores.npz',
       ('045','historic','common','vit'):'public-rebuild-v1/predictions/vit-full/scores.npz',
       ('045','historic','common','siglip'):'QARC-NEXT-003/siglip-full/scores.npz',
       ('045','historic','common','oidv2'):'QARC-NEXT-010/resnet-old/scores.npz',
       ('045','historic','coco','vit'):'QARC-NEXT-007B/vit-analysis/scores.npz',
       ('045','transfer043','old601','vit'):'QARC-032-042/clip-v2/scores.npz',
       ('050','all','old601','vit'):'QARC-044-055/oi/score/matrix.npz',
       ('050','all','coco','vit'):'QARC-044-055/coco/score/matrix.npz'}
    weights={p:sha(A/p) for p in ['public-rebuild-v1/weights/ViT-B-32.pt','QARC-NEXT-003/siglip-model/model.safetensors','QARC-NEXT-009/oidv2-resnet_v1_101.ckpt.tar.gz','QARC-NEXT-009/official-tf/oidv2-resnet_v1_101.ckpt.data-00000-of-00001']}
    assert weights['public-rebuild-v1/weights/ViT-B-32.pt']==load(R/'QARC-NEXT-038/inference.json')['model_sha']
    assert weights['QARC-NEXT-009/oidv2-resnet_v1_101.ckpt.tar.gz']==load(R/'QARC-NEXT-009/evidence/supervised-assets.json')['archive_sha256']
    assert weights['QARC-NEXT-003/siglip-model/model.safetensors']==load(R/'QARC-NEXT-003/evidence/siglip-full-summary.json')['weights_sha256']
    fit=load(R/'QARC-NEXT-038/contrast.json')
    fit_c=load(R/'QARC-NEXT-007B/evidence/vit-fit-parameters.json')
    fit_o=load(R/'QARC-NEXT-006/evidence/vit-parameters.json')['parameters']['standardized']
    cal={x['model']:x['calibration'] for x in load(R/'QARC-NEXT-010/evidence/visual-run-index.json')['runs'] if x['dataset']=='common'}
    inputs=load(R/'QARC-NEXT-050/inputs.json')
    rows=defaultdict(list)
    public={}
    for stage in ['045','050']:
        for fn in ['contracts.gz','graphs.json']:
            p=R/f'QARC-NEXT-{stage}'/fn;public[p.relative_to(R).as_posix()]=sha(p)
        with gzip.open(R/f'QARC-NEXT-{stage}'/'contracts.gz') as f:
            for i,z in enumerate(map(json.loads,f)):
                rows[stage,z['group'] if stage=='045' else 'all',z['axis'],z['model']].append((i,z['key'],z['s']))
    for p in ['QARC-NEXT-038/contrast.json','QARC-NEXT-007B/evidence/vit-fit-parameters.json','QARC-NEXT-006/evidence/vit-parameters.json','QARC-NEXT-010/evidence/visual-run-index.json','QARC-NEXT-050/inputs.json','QARC-NEXT-075/vectors.csv']:
        public[p]=sha(R/p)
    assert set(rows)==set(src)
    images=set();idset=set();manifest=[];groups=[]
    drift=[]
    for key,path in src.items():
        stage,split,axis,m=key;domain='coco' if axis=='coco' else 'oi'
        labels,edges=load(R/f'QARC-NEXT-{stage}'/'graphs.json')[axis]
        matrix=sha(A/path)
        if stage=='050':
            plan=load(B/domain/'plan.json')
            assert matrix==inputs[domain]['matrix.npz'] and sha(B/domain/'plan.json')==inputs[domain]['plan.json']
            assert sha(B/domain/'ledger.json')==inputs[domain]['ledger.json']
            look={r['id']:(B/domain/f"{r['i']}.jpg") for r in plan}
        if split=='transfer043':assert matrix==load(R/'QARC-NEXT-038/inference.json')['outputs']
        with np.load(A/path,allow_pickle=False) as z:
            ids=list(map(str,z['ids']));mids=z['axis' if stage=='050' else 'mids'].tolist()
            raw=z['logits' if axis=='common' else 'cos']
            columns=[mids.index(j) for j in labels];assert len(set(columns))==len(labels)
            prefix=('NEXT050:'+domain if stage=='050' else 'QARC-LONG-001:'+domain.upper())+':'
            index={hashlib.sha256((prefix+i).encode()).hexdigest()[:20]:j for j,i in enumerate(ids)}
            assert len(index)==len(ids)
            for i,token,s in rows[key]:
                j=index[token];uid=ids[j]
                x=raw[j,columns].astype(float)
                if axis=='common':
                    f=cal[m]['folds'][uid];params=cal[m]['calibration'][f]
                    assert f==params['fold']
                    mu,sd=params['mu'],params['sigma'];recipe='5fold'
                elif domain=='coco':mu,sd=fit_c['center'],fit_c['scale'];recipe='COCO-fit'
                elif split=='historic':mu,sd=fit_o['center'],fit_o['scale'];recipe='1000fit'
                else:mu,sd=fit['mu'],fit['sigma'];recipe='936fit'
                rebuilt=(np.rint(expit((x-mu)/sd)*2**40).astype(np.int64)*25).tolist()
                if rebuilt!=s and '--diagnose' in sys.argv:
                    sys.path.insert(0,str(R/'QARC-NEXT-075'))
                    from replay import edge_order,raw as solve_edges
                    order=edge_order(len(labels),edges)
                    def signature(y,k):
                        q=sorted(range(len(y)),key=lambda a:(-y[a],labels[a]))[:k]
                        w,_=solve_edges(y,q,order)
                        return q,{r:e for r,(e,l) in w.items()}
                    drift.append(dict(source=stage,index=i,cells=sum(a!=b for a,b in zip(rebuilt,s)),max_ticks=max(abs(a-b) for a,b in zip(rebuilt,s)),same_k5k6=all(signature(s,k)==signature(rebuilt,k) for k in [5,6])))
                else:assert rebuilt==s,(stage,i)
                if stage=='050':p=look[uid]
                elif split=='transfer043':
                    record=load(A/'QARC-032-042/id-matched-v2'/(uid+'.json'))
                    p=Path(record['file'])
                    assert p.parent.name in ['id-matched-v1','id-matched-v2','images'] and p.resolve().is_relative_to(A.resolve())
                    assert sha(p)==record['sha']
                elif domain=='coco':p=A/'QARC-NEXT-007B/media/jpg'/(uid+'.jpg')
                else:p=A/'public-rebuild-v1/images'/(uid+'.jpg')
                content=sha(p);images.add(content);idset.add((domain,uid))
                manifest.append([stage,i,domain,uid,content,digest(s)])
        groups.append(dict(stage=stage,split=split,axis=axis,model=m,source=path,recipe=recipe,rows=len(rows[key]),matrix_sha256=matrix,axis_sha256=digest(labels),edges_sha256=digest(edges)))
        print(key,len(rows[key]),flush=True)
    result=dict(kind='INDEPENDENT_RESEARCH_BASELINE',scope='exploratory-conditioned-replay',version=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__),vectors=len(manifest),unique_domain_ids=len(idset),unique_byte_hashes=len(images),private_manifest_sha256=digest(sorted(manifest)),groups=groups,weights=weights,public=public)
    print('CHECKED',len(manifest),len(idset),len(images))
    if '--diagnose' in sys.argv:
        print('diagnosis',result['version'],drift)
        return
    out=D/'manifest.json'
    if '--check' in sys.argv:
        old=load(out)
        assert {**old,'version':None}=={**result,'version':None}
    else:out.write_text(json.dumps(result,indent=1)+'\n',encoding='utf8')
if __name__=='__main__':audit()
