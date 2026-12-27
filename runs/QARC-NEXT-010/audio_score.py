"""Infer admitted FSD50K recordings under a separately committed, data-bound protocol."""
import argparse
from collections import Counter,defaultdict
from math import gcd
from pathlib import Path
import sys
from time import perf_counter
import wave

import numpy as np
from scipy.signal import resample_poly
from scipy.special import expit
from common import TAUS,bound,checked,digest,dump,evidence,load,write_csv
from coverage import rate_fields,wilson
from diagnose import SCALE,TAUS as GRID_TAU,Scores,query_sets
from infer import npz_atomic
from reanalyse import EdgeBoxes
from repair import project
from secondary import write_rows
from verify_saved import certified_projection
from visual import graph_data,raw_enum

RATE=16000


def waveform(path):
    with wave.open(str(path),'rb') as f:
        if f.getnchannels()!=1 or f.getsampwidth()!=2:
            raise ValueError('sample no longer matches validated media type')
        sr=f.getframerate()
        v=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(np.float32)/32768
    div=gcd(sr,RATE)
    return resample_poly(v,RATE//div,sr//div).astype(np.float32)


def provider(assets,device):
    import torch
    sys.path.insert(0,str(assets/'QARC-NEXT-003/packages'))
    sys.path.insert(0,str(assets/'QARC-NEXT-005/overlay'))
    import torchaudio
    from transformers import AutoFeatureExtractor,AutoModelForAudioClassification

    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    model_dir=assets/'QARC-NEXT-004/external/ast'
    pinned=load(evidence('009')/'fsd-metadata-audit.json')['release_sha256']
    for f in ('config.json','model.safetensors'):
        checked(model_dir/f,pinned[f'ast/{f}'])
    legacy=load(evidence('005').parent/'protocol.json')
    checked(model_dir/'preprocessor_config.json',legacy['input_sha256']['ast_processor'])
    config=AutoFeatureExtractor.from_pretrained(model_dir,local_files_only=True)
    model=AutoModelForAudioClassification.from_pretrained(model_dir,local_files_only=True,use_safetensors=True).to(device).eval()

    def kaldi(samples):
        feat=torchaudio.compliance.kaldi.fbank(torch.from_numpy(samples).unsqueeze(0),sample_frequency=16000,
                    num_mel_bins=128,window_type='hanning',dither=0,frame_length=25,frame_shift=10)
        feat=torch.nn.functional.pad(feat[:1024],(0,0,0,max(0,1024-len(feat))))
        return (feat-config.mean)/(2*config.std)

    def encode(signals,smoke=False):
        frontend=torch.stack([kaldi(x) for x in signals])
        if smoke:
            hold=config(signals,sampling_rate=16000,return_tensors='pt')['input_values']
            if not torch.allclose(hold,frontend,atol=1e-5,rtol=0):
                raise ArithmeticError('official AST processor vs Kaldi parity failed')
        with torch.inference_mode():
            scores=model(input_values=frontend.to(device)).logits.detach().cpu().numpy()
        if scores.shape!=(len(signals),527) or not np.isfinite(scores).all():
            raise ValueError('AST output axis invalid')
        return scores
    resource={'torch':torch.__version__,'torchaudio':torchaudio.__version__}
    if device=='cuda':
        torch.cuda.reset_peak_memory_stats()
        resource.update(cuda=torch.version.cuda,resident_bytes=torch.cuda.memory_allocated())
    return encode,resource


def pair_boot(counts,seed):
    vals=np.asarray(counts,dtype=int)
    if not len(vals):
        return None
    rng=np.random.default_rng(seed)
    stats=[]
    for _ in range(2000):
        v=vals[rng.integers(0,len(vals),len(vals))]
        d=int(v[:,0].sum())
        if d:
            stats.append(v[:,1].sum()/d)
    return np.quantile(stats,[.025,.975]).tolist() if stats else None


def first_gate(graph, fit, batches, metadata):
    data=np.concatenate(batches).astype(float)
    reference=fit.astype(float)
    mapped=expit((data-reference.mean())/reference.std(ddof=0))
    grid=np.rint(np.ldexp(mapped,40)).astype(np.int64)*25
    boxes=EdgeBoxes(graph.n,list(zip(graph.ep.tolist(),graph.ec.tolist(),strict=True)))
    if len(grid)!=100:
        raise ValueError('audio first phase did not contain precisely the first 100 groups')
    for i,values in enumerate(grid):
        state=Scores(graph,values)
        q=np.lexsort((graph.lex,-values))[:4].tolist()
        for tau in GRID_TAU:
            proposed,edits=state.l0(q,tau)
            expected,sets=raw_enum(values,q,tau,graph,boxes.layers)
            if proposed!=expected or (sets and tuple(edits) not in sets):
                raise ValueError(f'first-100 audio independent oracle failed: {metadata[i]["id"]}')
    return dict(approved_batches=100,l0_independent_cases=300)


def run(assets,local,published,ref,device):
    begin=perf_counter()
    protocol=bound('audio-freeze.json',ref)
    if protocol['status']!='admitted_and_authorized_cross_modal':
        raise ValueError('Ranged acquisition lock cannot authorize model inference')
    configured=load(checked(local/'audio-admitted-local.json',protocol['admitted_manifest_sha256']))
    if (configured['graph']!=protocol['graph'] or len(configured['fit'])!=protocol['fit_groups'] or
        len(configured['eval'])!=protocol['eval_groups']):
        raise ValueError('fit/eval counts or graph differ from frozen admission')
    g=graph_data(configured['mids'],configured['edges'])
    axis=[configured['ast_output_indices'][mid] for mid in g.mids]
    for key in ('group','uploader','sha256','pcm_sha256'):
        values=[row[key] for row in configured['fit']+configured['eval']]
        if len(values)!=len(set(values)):
            raise ValueError(f'cross split group repeated: {key}')
    target=local/'audio-scored'
    target.mkdir(exist_ok=True)
    encode,env=provider(assets,device)
    start=perf_counter()
    data={}
    batches=[]
    gate_result=None
    for role in ('fit','eval'):
        logits=[]
        rows=configured[role]
        for start_idx in range(0,len(rows),4 if device=='cuda' else 2):
            block=rows[start_idx:start_idx+(4 if device=='cuda' else 2)]
            output=target/f'{role}-{start_idx:04}.npz'
            receipt=output.with_suffix('.json')
            ids=[r['id'] for r in block]
            if receipt.exists():
                saved=load(receipt)
                if saved['freeze']!=ref:
                    raise ValueError('uncertain audio cache scope')
                with np.load(checked(output,saved['sha256']),allow_pickle=False) as f:
                    if f['ids'].tolist()!=ids:
                        raise ValueError('audio score identity changed')
                    scores=f['scores']
            else:
                signals=[waveform(checked(local/'audio-media'/f"{r['id']}.wav",r['sha256'])) for r in block]
                scores=encode(signals,smoke=start_idx==0)
                npz_atomic(output,ids=ids,scores=scores)
                saved=dict(sha256=digest(output),freeze=ref,ids=ids,role=role,device=device)
                dump(receipt,saved)
            logits.append(scores[:,axis])
            batches.append(saved)
            if role=='eval' and start_idx+len(block)==100:
                gate_result=first_gate(g,data['fit'],logits,rows[:100])
                dump(target/'first-100-gate.json',dict(gate_result,freeze=ref))
                print('First 100 evaluation groups passed independent solver gate',flush=True)
            if role=='eval' and start_idx>=100 and gate_result is None:
                raise ValueError('remaining evaluation scores requested before the first-100 gate')
        data[role]=np.concatenate(logits)
        print('Audio',role,len(rows),'actual inference receipts',flush=True)
    import math
    from hashlib import sha256
    fit=data['fit'].astype(float)
    order=sorted(range(len(fit)),key=lambda i:sha256(f'{protocol["fold_seed"]}:{configured["fit"][i]["group"]}'.encode()).hexdigest())
    folds=np.empty(len(order),int)
    folds[order]=np.arange(len(order))%5
    params=[]
    for fold in (*range(5),None):
        x=fit if fold is None else fit[folds!=fold]
        scalar=x.ravel()
        mu,sd=float(x.mean()),float(x.std(ddof=0))
        ref_mu=math.fsum(scalar)/len(scalar)
        ref_sd=(math.fsum((x-ref_mu)**2 for x in scalar)/len(scalar))**.5
        if max(abs(mu-ref_mu),abs(sd-ref_sd))>1e-12 or not sd>0:
            raise ValueError('new fit-only calibration reconstruction failed')
        params.append(dict(fold=fold,mean=mu,std=sd,fit_groups=len(x),max_reconstruction_delta=max(abs(mu-ref_mu),abs(sd-ref_sd))))
    main=params[-1]
    matrix=expit((data['eval'].astype(float)-main['mean'])/main['std'])
    grids=np.rint(np.ldexp(matrix,40)).astype(np.int64)*25
    boxes=EdgeBoxes(g.n,list(zip(g.ep.tolist(),g.ec.tolist(),strict=True)))
    cases=[]
    audits=Counter(gate_result or {})
    budget_cases=[]
    for i,row in enumerate(configured['eval']):
        state=Scores(g,grids[i])
        for f,k,q in query_sets(g,state.s,row['id']):
            if f=='shared_descendant':
                if q:
                    raise ValueError('frozen audio topology changed')
                continue
            for t,tau in enumerate(GRID_TAU):
                val=dict(id=row['id'],group=row['group'],f=f,k=k,t=t,q=q,status='evaluated' if q else 'empty' if f=='threshold' else 'unmatched')
                if q:
                    cost,edit=state.l0(q,tau)
                    s=state.singletons(q,tau,False)
                    if i%37==0 and (i>=100 or f!='top' or k!=4):
                        expected,solutions=raw_enum(state.s,q,tau,g,boxes.layers)
                        if expected!=cost or (solutions and tuple(edit) not in solutions):
                            raise ValueError('audio independent L0 verification failed')
                        audits['L0_enum']+=1
                    val.update(l0=cost,single=s,edits=edit,
                               antichain=not any(b in g.comparable[a] for a in q for b in q))
                    if f=='top' and k==4:
                        p=project(state,q,tau)
                        certified_projection(state,q,tau,p)
                        single=[boxes.isolated_cost(state.s,[v],tau) for v in q]
                        if i<16:
                            objective,residual=boxes.lp(state.s,q,tau)
                            if ((objective is None and p['status']!='infeasible') or
                                (objective is not None and ('lower' not in p or
                                   not p['lower']/SCALE-1e-8<=objective<=p['upper']/SCALE+1e-8 or residual>1e-8))):
                                raise ValueError('audio full LP audit failed')
                            audits['L1_full_LP']+=1
                        budget_cases.append(dict(id=row['id'],group=row['group'],t=t,query=q,solution=p,single=single))
                cases.append(val)
    counts=defaultdict(Counter)
    groups=defaultdict(list)
    unique={}
    for r in cases:
        key=r['f'],r['k'],r['t']
        c=counts[key]
        c['allocated']+=1
        if r['status']!='evaluated':
            c[r['status']]+=1
            continue
        d=all(v in (0,1) for v in r['single'])
        hidden=d and (r['l0'] is None or r['l0']>1)
        c['N']+=1
        c['D']+=d
        c['K']+=hidden
        c['joint_infeasible']+=r['l0'] is None
        c['singleton_infeasible']+=None in r['single']
        c['joint_feasible_singleton_infeasible']+=r['l0'] is not None and None in r['single']
        c['joint_infeasible_in_D']+=r['l0'] is None and d
        groups[key].append((d,hidden))
        if r['f']=='top' and r['k']==4:
            key2=r['group'],tuple(sorted(r['q']))
            old=unique.get(key2,(False,False,r['antichain']))
            unique[key2]=(old[0] or d,old[1] or hidden,old[2])
    table=[]
    for (f,k,t),c in sorted(counts.items()):
        row=dict(family=f,k=k,tau=TAUS[t],**rate_fields(c['N'],c['D'],c['K']),
            **{key:c[key] for key in ('allocated','empty','unmatched','joint_infeasible','singleton_infeasible',
             'joint_feasible_singleton_infeasible','joint_infeasible_in_D')},
            bootstrap_cluster_CI=pair_boot(groups[f,k,t],20261227+t),
            finite_D=c['D']-c['joint_infeasible_in_D'],finite_K=c['K']-c['joint_infeasible_in_D'],unresolved=0)
        table.append(row)
    for name,rows in [('audio-l0',cases),('audio-l1',budget_cases)]:
        write_rows(published/f'{name}.raw.jsonl.gz',rows)
    write_csv(published/'audio-cells.csv',table)
    if device=='cuda':
        import torch
        env['peak_allocated_bytes']=torch.cuda.max_memory_allocated()
    d=sum(x[0] for x in unique.values())
    k=sum(x[1] for x in unique.values())
    dump(published/'audio-score-summary.json',dict(freeze=ref,cells=len(table),allocated=sum(r['allocated'] for r in table),
        fit_groups=len(configured['fit']),evaluation_groups=len(configured['eval']),fit_reconstruction=params,
        fold_keys={r['group']:int(folds[i]) for i,r in enumerate(configured['fit'])},
        unique_bundle=dict(N=len(unique),D=d,K=k,antichain_hidden=sum(x[1] and x[2] for x in unique.values())),
        verification=dict(audits),mask_note='absence not negative; main anchor exposure is label-free',
        training_overlap='unknown beyond exact metadata crosswalk; scoped independent collection only',
        batch_receipts=batches,device=device,environment=env,
        raw_sha256={name:digest(published/f'{name}.raw.jsonl.gz') for name in ('audio-l0','audio-l1')},
        wall_seconds=perf_counter()-begin))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('assets','out','published'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--freeze',required=True)
    p.add_argument('--device',default='cuda',choices=('cuda','cpu'))
    args=p.parse_args()
    run(args.assets,args.out,args.published,args.freeze,args.device)
