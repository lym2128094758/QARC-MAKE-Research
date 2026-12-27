"""Counterfactual old tau-capped edit domain on exactly the NEXT-010 queries."""
from audit16 import *
def main():
    summary=[]; changed=[]; start=time.perf_counter()
    for ds,m in [('old601','siglip'),('common','vit'),('common','siglip'),('common','oidv2'),('coco','vit'),('coco','siglip'),('coco','rn50')]:
        if ds=='old601':
            ids,axis,edges,s=old(m)
        else:
            ids,axis,edges,data,fixed,meta=load('OI' if ds=='common' else 'COCO',m)
            if ds=='common':
                s=meta['grid']
            else:
                r=next(b for b in read(V/'visual-run-index.json')['runs'] if b['dataset']==ds and b['model']==m)['calibration']
                s=grid(expit((data['cos']-r['fit_mu'])/r['fit_sd']))
        g=Dag(axis,edges)
        mx,_,_=maximum(g,s,EPS)
        for (f,k,tj),block in groups10(ds,m,ids):
            t=TAU[tj]
            by=co.defaultdict(list)
            for i,r in block:
                if r['status']=='evaluated' and not r['boundary']:
                    d=all(v in (0,1) for v in r['single'])
                    by[len(r['q'])].append((i,r['q'],d,d and (r['joint'] is None or r['joint']>1)))
            for n,entries in by.items():
                ix,q,d,h=map(np.asarray,zip(*entries))
                cap_d=mx[ix]<=2*t
                # Releasing at most one to the background box = holding every other query fixed.
                ok=np.zeros(len(ix),bool)
                for j in range(n):
                    rest=np.delete(q,j,axis=1)
                    for l in range(0,len(ix),256):
                        sl=slice(l,l+256)
                        ok[sl]|=raw(g,s[ix[sl]],rest[sl],t,EPS,[])
                cap_k=cap_d&~ok
                assert not (cap_d&~d).any() and not (cap_d&h&~cap_k).any()
                cell=len(summary)
                summary.append(dict(cell=cell,dataset=ds,model=m,family=f,design_k=k,actual_k=n,tau=T[tj],N=len(d),
                   D=int(d.sum()),K=int(h.sum()),legacy_D=int(cap_d.sum()),legacy_K=int(cap_k.sum()),
                   D_lost=int((d&~cap_d).sum()),K_lost_outside=int((h&~cap_d).sum()),K_extra_common=int((cap_k&~h).sum())))
                for j in np.flatnonzero((cap_d!=d)|(cap_k!=h)):
                    changed.append([cell,token('COCO' if ds=='coco' else 'OI',ids[ix[j]]),q[j].tolist(),
                       int(d[j]),int(h[j]),int(cap_d[j]),int(cap_k[j])])
        print(ds,m,len(summary),len(changed),flush=True)
    csv_out(E/'legacy.csv',summary)
    dump_rows(E/'legacy-switches.jsonl.gz',changed)
    print('Totals',{k:sum(v[k] for v in summary) for k in ('N','D','K','legacy_D','legacy_K','D_lost','K_lost_outside','K_extra_common')})
    print('seconds',time.perf_counter()-start,'script',sha(Path(__file__)))
if __name__=='__main__':
    check();main()
