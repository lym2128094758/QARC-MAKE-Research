"""Recompute every single incoming-edge ablation, retaining zero effects and all switches."""
from audit16 import *
from scipy.stats import binomtest
from itertools import groupby
def prepare_graph(axis,links):
    g=Dag(axis,links)
    multi={b for b,n in co.Counter(g.child).items() if n>1}
    changes=[]
    for edge in g.edges:
        a,b=edge
        if b not in multi:
            continue
        other=Dag(axis,[(axis[u],axis[v]) for u,v in g.edges if (u,v)!=edge])
        pos=[]; new=[]
        for j,p in enumerate(sorted(g.distance)):
            d=other.distance.get(p,3*SCALE)
            if d!=g.distance[p]:
                assert d>g.distance[p]
                pos.append(j); new.append(d)
        changes.append((edge,other,np.array(pos),np.array(new)))
    return g,multi,changes
def tally(s,q,g,tau,ix,dist):
    """Count blocking pairs for D and for each candidate one-edit repair."""
    a,b=g.path_left[ix],g.path_right[ix]
    role=np.zeros(s.shape,dtype=np.int16)
    role[np.arange(len(q))[:,None],q]=1<<np.arange(q.shape[1])
    x,y=role[:,a],role[:,b]
    u=x|y
    gap=s[:,b]-s[:,a]-dist
    hard=(gap>2*tau)&(u!=(1<<q.shape[1])-1)
    conflict=gap>tau*((x==0).astype(np.int64)+(y==0))
    counts=[hard.sum(1)]
    counts.extend((conflict&((u&(1<<j))==0)).sum(1) for j in range(q.shape[1]))
    return np.array(counts),conflict,hard
def masks(c):
    d=c[0]==0
    return d,d&(c[1:]>0).all(0)
def run():
    began=time.perf_counter()
    graphs={}; summaries=[]; ablations=[]; switched=[]; examples=[]; edge_map=[]; targeted=[]
    refs=list(table(E/'confusion.csv'))
    def cells():
        for ds,m in [('old601','siglip'),('common','vit'),('common','siglip'),('common','oidv2'),('coco','vit'),('coco','siglip'),('coco','rn50')]:
            if ds=='old601':
                ids,axis,edges,s=old(m)
            else:
                ids,axis,edges,data,fixed,meta=load('OI' if ds=='common' else 'COCO',m)
                if ds=='common':
                    s=meta['grid']
                else:
                    p=next(b for b in read(V/'visual-run-index.json')['runs'] if b['dataset']==ds and b['model']==m)['calibration']
                    s=grid(expit((data['cos']-p['fit_mu'])/p['fit_sd']))
            if ds not in graphs:
                graphs[ds]=prepare_graph(axis,edges)
            g,multi,ed=graphs[ds]
            keys=[token('COCO' if ds=='coco' else 'OI',x) for x in ids]
            def visual():
                for (f,k,tj),block in groups10(ds,m,ids):
                    z=co.defaultdict(list)
                    for i,r in block:
                        if r['status']=='evaluated' and not r['boundary']:
                            d=all(u in (0,1) for u in r['single'])
                            z[len(r['q'])].append((i,r['q'],d,d and (r['joint'] is None or r['joint']>1)))
                    for n,b in sorted(z.items()):
                        ref,=[r for r in refs if (r['source'],r['dataset'],r['model'],r['query'],int(r['design_k']),float(r['tau']),int(r['actual_k']))==('010',ds,m,f,k,T[tj],n)]
                        yield int(ref['cell']),tj,b
            for name,score in [('010',s)]+([('native',grid(expit(data['logits'])))] if ds=='common' and m=='siglip' else []):
                mx,di,path=maximum(g,score,EPS)
                for tj,tau in enumerate(TAU):
                    # Exhaustive existence scan for ANY 2-point query, separate from observed queries.
                    bad=score[:,g.path_right]-score[:,g.path_left]>g.path_gap+2*tau
                    uu=np.flatnonzero(bad.sum(1)==1)
                    if len(uu):
                        j=bad[uu].argmax(1)
                        q=np.column_stack([g.path_left[j],g.path_right[j]])
                        assert singles(g,score[uu],q,tau,EPS).all()
                        targeted.extend([ds,m,name,T[tj],keys[u],q[l].tolist(),int(mx[u]),path[u]] for l,u in enumerate(uu))
                    edge_map.append(dict(dataset=ds,model=m,source=name,tau=T[tj],N=len(ids),full_bg=int((mx<=2*tau).sum()),
                      any_k2_exception=len(uu),worst_path_multi=int(sum(bool(set(p)&multi) for p in path)),
                      excluded_worst_multi=int(sum(mx[j]>2*tau and bool(set(p)&multi) for j,p in enumerate(path))),
                      multiparents=len(multi),multi_incoming=len(ed),nodes=g.n,edges=len(g.edges)))
                if name=='010':
                    batches=visual()
                else:
                    q=tops(fixed,axis)
                    def native():
                        for tj,tau in enumerate(TAU):
                            ref,=[r for r in refs if (r['source'],r['dataset'],r['model'],r['recipe'],r['query'],float(r['tau']))==('LONG','OI','siglip','native','fixed',T[tj])]
                            d=singles(g,score,q,tau,EPS); k=d&~joint(g,score,q,tau,EPS)
                            assert (d.sum(),k.sum())==(int(ref['D']),int(ref['K']))
                            yield int(ref['cell']),tj,[(i,v,d[i],k[i]) for i,v in enumerate(q)]
                    batches=native()
                for cell,tj,batch in batches:
                    yield ds,m,name,keys,score,mx,path,cell,tj,batch
                print(ds,m,name,len(summaries),len(ablations),len(switched),round(time.perf_counter()-began,1),flush=True)
    for ds,m,name,keys,score,mx,path,cell,tj,batch in cells():
        g,multi,ed=graphs[ds]; tau=TAU[tj]
        ii,q,ref,hits=map(np.asarray,zip(*sorted(batch)))
        s=score[ii]; n=len(ii)
        cnt,con,hard=tally(s,q,g,tau,slice(None),g.path_gap)
        d,k=masks(cnt)
        if not (np.array_equal(d,ref) and np.array_equal(k,hits)):
            first_error('original joint or D disagrees',dict(cell=cell))
        p_multi=np.array([bool(set(g.paths[p])&multi) for p in sorted(g.distance)])
        touched=(con[:,p_multi]).any(1)
        dep=np.zeros(n,bool); enters=dep.copy(); new=dep.copy()
        dep_by_child=co.Counter()
        for (a,b),other,pos,dist in ed:
            before,_,_=tally(s,q,g,tau,pos,g.path_gap[pos])
            after,_,_=tally(s,q,g,tau,pos,dist)
            updated=cnt-before+after
            nd,nk=masks(updated)
            assert (updated>=0).all() and not (d&~nd).any() and not (d&nk&~k).any()
            exit_k=k&~nk
            gain_d=nd&~d
            new_k=nk&~d
            dep|=exit_k; enters|=gain_d; new|=new_k
            for j in np.flatnonzero(exit_k):
                dep_by_child[int(j),int(b)]+=1
            flip=np.flatnonzero(exit_k|gain_d)
            if len(flip):
                check_d=singles(other,s[flip],q[flip],tau,EPS)
                check_k=check_d&~joint(other,s[flip],q[flip],tau,EPS)
                if not (np.array_equal(check_d,nd[flip]) and np.array_equal(check_k,nk[flip])):
                    first_error('edge replay mismatch',dict(cell=cell,edge=[a,b]))
            for j in flip:
                changed=[]
                for h,p in enumerate(pos):
                    u,v=int(g.path_left[p]),int(g.path_right[p])
                    if not (con[j,p] or hard[j,p]):
                        continue
                    gap=int(s[j,v]-s[j,u])
                    threshold=int(tau)*(int(u not in q[j])+int(v not in q[j]))
                    if gap>dist[h]+min(threshold,2*tau) and dist[h]<3*SCALE and gap>dist[h]+2*tau:
                        continue
                    changed.append([g.paths[u,v],other.paths.get((u,v)),gap,threshold])
                switched.append([cell,keys[ii[j]],a,b,int(d[j]),int(k[j]),int(nd[j]),int(nk[j]),changed])
            ablations.append(dict(cell=cell,parent=g.axis[a],child=g.axis[b],parent_id=a,child_id=b,
                alternative_hops=other.distance.get((a,b),0)//EPS or None,changed_pairs=len(pos),
                longer_routes=int((dist<3*SCALE).sum()),N=n,D=int(d.sum()),K=int(k.sum()),after_D=int(nd.sum()),
                after_K=int(nk.sum()),shared_D=int(d.sum()),loss_common=int(exit_k.sum()),gain_common=0,
                entry_D=int(gain_d.sum()),entry_K=int(new_k.sum()),exit_D=0,raw_checked=len(flip)))
        both={j for (j,b),count in dep_by_child.items() if count>=2}
        for j in np.flatnonzero(k):
            examples.append([cell,keys[ii[j]],int(touched[j]),int(dep[j]),int(int(j) in both),q[j].tolist(),
                [g.paths[p] for p in (tuple(map(int,(g.path_left[r],g.path_right[r]))) for r in np.flatnonzero(con[j]))]])
        summaries.append(dict(cell=cell,dataset=ds,model=m,source=name,query=refs[cell]['query'],tau=T[tj],actual_k=q.shape[1],
            N=n,D=int(d.sum()),K=int(k.sum()),query_multi=int(np.isin(q,list(multi)).any(1).sum()),
            conflict_multi=int(touched.sum()),K_conflict_multi=int((k&touched).sum()),K_lost_any=int(dep.sum()),
            K_two_incoming_same_child=len(both),entered_D_any=int(enters.sum()),entered_K_any=int(new.sum())))
    csv_out(E/'graph-budget.csv',edge_map)
    csv_out(E/'multi.csv',summaries)
    csv_out(E/'deletions.csv',ablations)
    dump_rows(E/'edge-switches.jsonl.gz',switched)
    dump_rows(E/'positive-paths.jsonl.gz',examples)
    dump_rows(E/'k2-search.jsonl.gz',targeted)
    summary=dict(seconds=time.perf_counter()-began,script=sha(Path(__file__)),cells=len(summaries),edges_cells=len(ablations),
       cases=sum(r['N'] for r in ablations),raw_switches=len(switched),targeted=len(targeted),positive=len(examples))
    dump(E/'edges.json',summary)
    print(summary)
if __name__=='__main__':
    check()
    run()
