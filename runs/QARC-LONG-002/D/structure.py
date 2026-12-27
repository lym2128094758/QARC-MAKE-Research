"""Deliberately invalid semantics on real cached numbers: engineering controls only."""
import time,datetime,sys,hashlib,json,subprocess,csv,random,platform
from pathlib import Path
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parents[1]/'QARC-NEXT-018'))
from inputs import graph,scores,queries,read,replay,S,EPS,pack,sha256,np,gzip
from collections import Counter
from graphlib import TopologicalSorter,CycleError
def run():
    now=lambda:datetime.datetime.now(datetime.timezone.utc).isoformat()
    commit=subprocess.check_output(['git','log','-1','--format=%H','--','structure.py'],cwd=H,text=True).strip()
    results=[];raw=[]
    for ds in ['common','coco']:
        ids,x,_=scores(ds,'vit');axis,E=graph(ds)
        q=np.array(queries(ds,'vit')['fixed_vit',4]) if ds=='common' else np.lexsort((np.broadcast_to(np.argsort(np.argsort(axis)),x.shape),-x),axis=1)[:,:4]
        order={v:[] for v in range(len(axis))}
        for a,b in E:order[b].append(a)
        seq=list(TopologicalSorter(order).static_order());rank={u:i for i,u in enumerate(seq)}
        inc=Counter(b for a,b in E);out=Counter(a for a,b in E)
        extra=[(a,b) for a,b in zip(seq,seq[1:]) if (a,b) not in E]
        ref=bytes.fromhex(read(H/'grid'/f'{ds}-budget-10-20-0-4.json')['bits'])
        t=S//5
        for arm in ['hub_remove','indegree_remove','chain_append','add_parent','replace_parent']:
            for p in [1,5,10,20,30,40,50]:
                btime=now();start=time.perf_counter()
                count=len(E)*p//100;key=ds+'-'+arm+'-'+str(p);g=set(E)
                if arm.endswith('remove'):
                    g-=set(sorted(E,key=lambda e:(-(out[e[0]] if arm=='hub_remove' else inc[e[1]]),e))[:count])
                elif arm=='chain_append':g.update(extra[:count])
                else:
                    cand=[(a,b) for b in seq if inc[b] for a in seq[:rank[b]] if (a,b) not in g]
                    random.Random(42).shuffle(cand);used=set()
                    for a,b in cand:
                        if b in used:continue
                        if arm=='replace_parent':g.remove((min(order[b]),b))
                        g.add((a,b));used.add(b)
                        if len(used)==count:break
                e=sorted(g,key=lambda pair:(rank[pair[1]],pair[0]));depth=[0]*len(axis)
                for u,v in e:
                    assert rank[u]<rank[v];depth[v]=max(depth[v],depth[u]+1)
                d=replay(x,q,t,e,False);k=d&~replay(x,q,t,e,True)
                # independent reverse envelope
                n=len(x);idx=np.arange(n)
                for single in [True,False]:
                    good=np.full(n,single)
                    for col in q.T:
                        lo=np.maximum(x-t,0);up=np.minimum(x+t,S)
                        if not single:lo[idx[:,None],q]=up[idx[:,None],q]=x[idx[:,None],q]
                        lo[idx,col]=0;up[idx,col]=S
                        for u,v in reversed(e):lo[:,u]=np.maximum(lo[:,u],lo[:,v]-EPS)
                        if single:good&=(lo<=up).all(1)
                        else:good|=(lo<=up).all(1)
                    assert ((good==d) if single else ((d&~good)==k)).all()
                base=np.frombuffer(ref,dtype='uint8');orig=(base&4)>0;valid=(base&2)>0
                if arm.endswith('remove'):assert not (valid&~d).any() and not (valid&~orig&k).any()
                elif arm!='replace_parent':assert not (d&~valid).any() and not (d&orig&~k).any()
                raw.append([key,e,np.packbits(d).tobytes().hex(),np.packbits(k).tobytes().hex()])
                results.append(dict(experiment_id='NEXT024-structure',run_id=key,git_commit=commit,dataset=ds,dataset_version='historical validation and artificial graph stress',dataset_hash=sha256(x.tobytes()).hexdigest(),model='ViT',model_checkpoint='NEXT006',method=arm,configuration=p,seed=42 if 'parent' in arm else None,split='analysis',sample_count=n,metric_definition='D,K artificial edges are not ontology evidence',start_time=btime,end_time=now(),runtime=time.perf_counter()-start,hardware='7845HX',environment=platform.python_version(),exit_status=0,output_path='structure.jsonl.gz',failure_reason='',edges=len(e),depth=max(depth),multi=sum(v>1 for v in Counter(b for a,b in e).values()),D=int(d.sum()),K=int(k.sum()),lost=int((orig&~k).sum()),gain=int((~orig&k).sum())))
                if p==20:print(key,len(e),max(depth),int(d.sum()),int(k.sum()),flush=True)
    with gzip.GzipFile(str(H/'structure.jsonl.gz'),'wb',mtime=0) as z:
        for r in raw:z.write(pack(r)+b'\n')
    with (H/'structure.csv').open('w',encoding='utf8',newline='') as f:
        z=csv.DictWriter(f,fieldnames=list(results[0]),lineterminator='\n');z.writeheader();z.writerows(results)
    print('PASS',len(results))
if __name__=='__main__':run()
