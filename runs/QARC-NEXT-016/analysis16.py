"""Repeated-measures description, joint blockers and forest witness validation."""
from audit16 import *
from scipy.stats import binomtest
from io11 import interval
def siglip(pack):
    ids,axis,links,data,fixed,meta=pack
    g=Dag(axis,links)
    q=tops(fixed,axis)
    summary=[]; pair=[]; evidence=[]; details={}
    for name,s in [('fivefold',meta['grid']),('native',grid(expit(data['logits'])))]:
        mx,di,paths=maximum(g,s,EPS)
        a,b=g.path_left,g.path_right
        margin=s[:,b]-s[:,a]-g.path_gap
        labels=np.zeros(s.shape,dtype=np.int8)
        labels[np.arange(len(q))[:,None],q]=1<<np.arange(4)
        x,y=labels[:,a],labels[:,b]
        for tj,tau in enumerate(TAU):
            d=mx<=2*tau
            h=d&~joint(g,s,q,tau,EPS)
            assert np.array_equal(d,singles(g,s,q,tau,EPS))
            # Distinguish compulsory edits caused by boxed backgrounds from query pairs.
            unary=((x==0)^(y==0))&(margin>tau)
            both=(x!=0)&(y!=0)&(margin>0)
            force=np.bitwise_or.reduce(np.where(unary,x|y,0),axis=1)
            count=np.array([int(z).bit_count() for z in force])
            residual=both&(((x|y)&force[:,None])==0)
            left=np.bitwise_and.reduce(np.where(residual,x|y,15),axis=1)
            has=residual.any(1)
            assert np.array_equal(h,d&((count>=2)|((count==1)&has)|(left==0)))
            details[name,tj]=(d,h,mx,count)
            k=int(h.sum()); n=len(q); D=int(d.sum())
            summary.append(dict(recipe=name,tau=T[tj],N=n,D=D,K=k,D_N=D/n,K_N=k/n,K_D=k/D if D else None,
                D_N_CI=interval(D,n),K_N_CI=interval(k,n),K_D_CI=interval(k,D),
                direct_exclusion=int((di>2*tau).sum()),multihop_only=int(((di<=2*tau)&~d).sum()),
                worst_direct=int(sum(len(p)==2 and not d[i] for i,p in enumerate(paths))),
                worst_long=int(sum(len(p)>2 and not d[i] for i,p in enumerate(paths))),
                K_two_forced=int((h&(count>=2)).sum()),K_one_plus_pair=int((h&(count==1)).sum()),
                K_pairs_only=int((h&(count==0)).sum()),score_median=float(np.median(s)/SCALE),
                **{f'p{int(j*100):02}':float(np.quantile(mx,j)/SCALE) for j in (0,.05,.25,.5,.75,.95,1)}))
            for j,u in enumerate(ids):
                p=paths[j]
                evidence.append(dict(u=token('OI',u),mode=name,t=T[tj],q=q[j].tolist(),D=int(d[j]),K=int(h[j]),
                  M=int(mx[j]),direct=int(di[j]),path=p,end_scores=[int(s[j,v]) for v in p],
                  forced=[int(v) for l,v in enumerate(q[j]) if force[j]&(1<<l)],
                  residual_pairs=[[int(a[z]),int(b[z])] for z in np.flatnonzero(residual[j])],
                  unary_paths=[g.paths[int(a[z]),int(b[z])] for z in np.flatnonzero(unary[j])]))
    for j,t in enumerate(T):
        d,h,m,c=details['fivefold',j]
        f,k,r,w=details['native',j]
        common=d&f
        lost=int((common&h&~k).sum()); gain=int((common&k&~h).sum())
        pair.append(dict(tau=t,N=len(d),common=int(common.sum()),exit_D=int((d&~f).sum()),enter_D=int((~d&f).sum()),
                neither=int((~d&~f).sum()),lost_common=lost,gain_common=gain,both_K=int((h&k).sum()),
                neither_K_common=int((common&~h&~k).sum()),exit_K=int((h&~f).sum()),entry_K=int((k&~d).sum()),
                exact_p=float(binomtest(lost,lost+gain).pvalue) if lost+gain else None,
                M_decreased=int((r<m).sum()),M_equal=int((r==m).sum()),M_increased=int((r>m).sum()),
                lost_to_zero_forced=int((common&h&~k&(w==0)).sum()),lost_to_one_forced=int((common&h&~k&(w==1)).sum())))
    csv_out(E/'siglip.csv',summary)
    csv_out(E/'siglip-paired.csv',pair)
    dump_rows(E/'siglip.jsonl.gz',evidence)
    print('paired',pair,flush=True)
def verify():
    start=time.perf_counter()
    base=list(table(E/'confusion.csv'))
    selected=co.defaultdict(list)
    for (cell,u,paths),pos in zip(rows(E/'forest.jsonl.gz'),rows(E/'positive-paths.jsonl.gz'),strict=True):
        assert [cell,u]==pos[:2]
        r=base[cell]
        ds='common' if r['dataset']=='OI' else r['dataset']
        selected[ds,r['model']].append((cell,u,paths,pos[5]))
    checks=co.Counter()
    for (ds,m),cases in selected.items():
        if ds=='old601':
            ids,axis,edges,s=old(m)
        else:
            pack=load('OI' if ds=='common' else 'COCO',m)
            ids,axis,edges,data,fixed,meta=pack
            if ds=='common':
                s=meta['grid']
                if m=='siglip':
                    siglip(pack)
                    native=grid(expit(data['logits']))
            else:
                p=next(b for b in read(V/'visual-run-index.json')['runs'] if b['dataset']==ds and b['model']==m)['calibration']
                s=grid(expit((data['cos']-p['fit_mu'])/p['fit_sd']))
        valid={(axis.index(a),axis.index(b)) for a,b in edges}
        idx={token('COCO' if ds=='coco' else 'OI',u):j for j,u in enumerate(ids)}
        for cell,u,paths,q in cases:
            r=base[cell]; t=int(r['tau_grid'])
            z=(native if r['recipe']=='native' else s)[idx[u]]
            parent={}
            for p in paths:
                for a,b in zip(p,p[1:]):
                    assert (a,b) in valid and parent.setdefault(b,a)==a
                a,b=p[0],p[-1]
                assert z[b]-z[a]>(len(p)-1)*EPS+t*((a not in q)+(b not in q))
            assert all(any(x not in (p[0],p[-1]) for p in paths) for x in q)
            checks[ds]+=1
    print('verified forest witnesses',checks,'seconds',time.perf_counter()-start,'script',sha(Path(__file__)))
if __name__=='__main__':
    check()
    verify()
