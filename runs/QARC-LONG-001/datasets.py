"""Load only the previous signed clean score and label assets."""
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize

from io_long import bound, e, read, rows, rank, REPO
from models import arrays, slices, common_scores, audio_scores
from oracle import Dag
from protocol import SEED


def ordered(a,ids,mids,field):
    return slices(a,ids,mids,field).astype(np.float64)


def oi(a,model,primary_only=False):
    ids,axis,links,locked,fixed,params=common_scores(REPO,a)
    pub=e(REPO,'010')
    info=read(pub/'visual-input-audit.json')
    fits=read(pub/'m5-fit-summary.json')['independent_fit'][model]
    old={'vit':'public-rebuild-v1/predictions/vit-full/scores.npz',
         'siglip':'QARC-NEXT-003/siglip-full/scores.npz',
         'oidv2':'QARC-NEXT-010/resnet-old/scores.npz'}[model]
    af='QARC-NEXT-010/resnet-fit/scores.npz' if model=='oidv2' else f'QARC-NEXT-006/{model}-full/scores.npz'
    raw=arrays(bound(a/old,fits['score_sha']))
    fit=arrays(bound(a/af,fits['fit_sha']))
    fit_ids=fit['ids'].tolist()
    if len(set(fit_ids))!=1000 or set(fit_ids)&set(ids):
        raise ValueError('OI fit/analysis overlap')
    fields={'logits':ordered(raw,ids,axis,'logits'),'fit':ordered(fit,fit_ids,axis,'logits')}
    if 'cos' in raw:
        fields['cos']=ordered(raw,ids,axis,'cos')
    run=next(r for r in read(pub/'visual-run-index.json')['runs'] if r['dataset']=='common' and r['model']==model)
    folds=np.array([run['calibration']['folds'][i] for i in ids])
    for key,loc,stamp,current in [
        ('labels','public-rebuild-v1/labels.npz',read(e(REPO,'006').parent/'protocol.json')['input_sha256']['old_labels'],ids),
        ('fit_labels','QARC-NEXT-006/labels.npz',read(e(REPO,'006')/'input-audit.json')['validation_labels_sha256'],fit_ids)]:
        fields[key]=ordered(arrays(bound(a/loc,stamp)),current,axis,'labels')
        if not np.isin(fields[key],(-1,0,1)).all():
            raise ValueError('invalid ternary labels')
    return ids,axis,links,fields,fixed,dict(eval_folds=folds,fit_ids=fit_ids,grid=locked[model]['grid'],
               fivefold=[r for r in params if r['model']==model])


def coco(a,model):
    src=e(REPO,'007B')
    cfg=read(src.parent/'protocol.json')
    obj=read(bound(src/'graph.json',cfg['graph_sha256']))
    axis=[x['id'] for x in obj['nodes']]
    links=[(x['parent'],x['child']) for x in obj['edges']]
    cohort=list(rows(bound(src/'cohort.jsonl.gz',cfg['cohort_sha256'])))
    ids=[x['id'] for x in cohort if x['role']=='analysis']
    fit_ids=[x['id'] for x in cohort if x['role']=='fit']
    if len(set(ids+fit_ids))!=4998 or len({r['group'] for r in cohort})!=4998:
        raise ValueError('COCO cohort overlap')
    indices=read(e(REPO,'010')/'visual-run-index.json')['runs']
    def load(m,role):
        path=f'QARC-NEXT-010/coco-siglip-{role}' if m=='siglip' else f'QARC-NEXT-007B/{m}-{role}'
        rec=next(r for r in indices if r['dataset']=='coco' and r['model']==m)
        return arrays(bound(a/path/'scores.npz',rec['calibration']['sources'][role]))
    raw=load(model,'analysis')
    fit=load(model,'fit')
    vi=ordered(load('vit','analysis') if model!='vit' else raw,ids,axis,'cos')
    data={'cos':ordered(raw,ids,axis,'cos'),'logits':ordered(raw,ids,axis,'logits'),'fit':ordered(fit,fit_ids,axis,'cos')}
    return ids,axis,links,data,vi,dict(fit_ids=fit_ids)


def audio(a):
    ids,axis,links,locked,manifest=audio_scores(REPO,a)
    receipt=read(e(REPO,'010')/'audio-score-summary.json')
    cols=[manifest['ast_output_indices'][m] for m in axis]
    data={}
    for role in ('fit','eval'):
        blocks=[]
        for j,entry in enumerate(r for r in receipt['batch_receipts'] if r['role']==role):
            val=arrays(bound(a/f'QARC-NEXT-010/audio-scored/{role}-{2*j:04}.npz',entry['sha256']))
            if val['ids'].tolist()!=entry['ids']:
                raise ValueError('AST batch order')
            blocks.append(val['scores'][:,cols])
        data['logits' if role=='eval' else 'fit']=np.vstack(blocks).astype(np.float64)
    fit_ids=[r['group'] for r in manifest['fit']]
    mapping=receipt['fold_keys']
    official=receipt['fit_reconstruction']
    return ids,axis,links,data,locked,dict(grid=locked,fit_ids=fit_ids,
              fit_folds=np.array([mapping[k] for k in fit_ids]),fit_moments=official,
              groups=[r['group'] for r in manifest['eval']])


def standard(x):
    mean=float(x.mean())
    sd=float(x.std())
    if not np.isfinite(sd) or sd<=0:
        raise ArithmeticError('invalid standard deviation')
    return mean,sd


def platt(x,y):
    good=y!=-1
    y=y[good]
    x=x[good]
    n1=int(y.sum())
    n0=len(y)-n1
    params=dict(positive=n1,negative=n0,unknown=int((~good).sum()))
    if min(n0,n1)<30:
        return None,params
    mean,sd=standard(x)
    z=(x-mean)/sd
    def loss(theta):
        a,b=theta
        u=a*z+b
        res=expit(u)-y
        return np.mean(np.logaddexp(0,u)-y*u)+5e-7*a*a,np.array([np.mean(res*z)+1e-6*a,np.mean(res)])
    fit=minimize(loss,[1.,0.],method='L-BFGS-B',jac=True,bounds=[(0.,None),(None,None)],
                 options=dict(maxiter=200,ftol=1e-14,gtol=1e-9))
    a,b=map(float,fit.x)
    grad=loss(fit.x)[1]
    residual=max(abs(grad[1]),max(0.,-grad[0]) if a==0 else abs(grad[0]))
    if not fit.success or residual>1e-6:
        raise ArithmeticError(f'Platt projected gradient {residual}, optimizer {fit.status}')
    return (mean,sd,a,b),dict(params,mu=mean,sigma=sd,slope=a,intercept=b,projected_gradient=float(residual))


def recipes(ds,d,meta,requested):
    x=d['logits']
    source=d['cos'] if ds=='COCO' else x
    result={}
    params={}
    for name in requested:
        if name in ('affine','cos_raw_numeric','cos_raw_equal'):
            cosine=d['cos']
            if np.any((cosine<-1)|(cosine>1)):
                raise ValueError('raw cosine outside [-1,1]')
            result[name]=(cosine+1)*.5
            params[name]={'domain':'native cosine' if name.startswith('cos_raw') else 'affine'}
        elif name=='native':
            result[name]=expit(x)
        elif name=='independent':
            mu,sd=standard(d['fit'])
            result[name]=expit((source-mu)/sd)
            params[name]={'mu':mu,'sigma':sd,'fit_n':len(d['fit'])}
        elif name=='fivefold' and ds=='OI':
            result[name]=None  # use immutable, independently replayed NEXT-011 integer grid
            params[name]=meta['fivefold']
        elif name=='fivefold':
            fold=meta.get('fit_folds')
            if fold is None:
                indices=sorted(range(len(d['fit'])),key=lambda i:rank(SEED,ds,meta['fit_ids'][i]))
                fold=np.empty(len(indices),int)
                fold[indices]=np.arange(len(indices))%5
            mapped=[]
            fit_params=[]
            for f in range(5):
                learn=d['fit'][fold!=f]
                mu,sd=standard(learn)
                mapped.append(expit((source-mu)/sd))
                fit_params.append(dict(fold=f,mu=mu,sigma=sd,fit_n=len(learn)))
            result[name]=np.mean(mapped,axis=0)
            params[name]=fit_params
        else:
            out=np.empty_like(x)
            folds=meta['eval_folds']
            records=[]
            for f in (range(5) if name=='platt' else [None]):
                sel=np.ones(len(x),bool) if f is None else folds==f
                xx,yy=(d['fit'],d['fit_labels']) if f is None else (x[~sel],d['labels'][~sel])
                coefficients,info=platt(xx,yy)
                records.append(dict(fold=f,train_images=len(xx),heldout_images=int(sel.sum()),**info))
                if coefficients is None:
                    out=None
                    break
                mu,sd,a,b=coefficients
                out[sel]=expit((x[sel]-mu)*a/sd+b)
            result[name]=out
            params[name]=records
    return result,params
