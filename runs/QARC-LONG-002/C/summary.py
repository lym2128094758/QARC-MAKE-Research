"""Post hoc fixed parent policies; no resampling of held-out units or refitting."""
from evaluate import *
import csv
def main():
    j=read(H/'audit.json')
    with gzip.open(H/'paths.jsonl.gz','rb') as f:events=list(map(json.loads,f))
    with gzip.open(H/'samples.jsonl.gz','rb') as f:cases=list(map(json.loads,f))
    cols=[]
    for r in j['results']:
        c=r['cell'];bycell=[x for x in events if x[0]==c]
        item={k:r[k] for k in ('cell','model','mode','tau','N','D','K','Qmulti','Kmulti','Kcritical','query_labels','observed_top4','score_sha','query_sha','start_time','end_time','runtime')}
        item.update(K_D=r['K']/r['D'] if r['D'] else '',K_N=r['K']/r['N'],D_N=r['D']/r['N'],exact_loss=r['forest']['upper'],active_inputs=len({(u,tuple(q)) for k,u,q,d,h in cases if c==k}))
        for rule,d in [('first',min),('last',max)]:
            choose={b:d(inc[b]) for b in multi}
            item[rule+'_loss']=sum(not survives([x for x in bad if all(choose.get(b,a)==a for a,b in zip(x[0],x[0][1:]))]) for cc,key,bad,necessary,factor in bycell)
        cols.append(item)
    with (H/'summary.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=cols[0],lineterminator='\n');w.writeheader();w.writerows(cols)
    print('first/last losses',[(x['cell'],x['first_loss'],x['last_loss']) for x in cols if x['K']])
    print('total',sum(x['first_loss'] for x in cols),sum(x['last_loss'] for x in cols))
    print('primary linear unique score hashes, query hashes',*[len({r[k] for r in cols if r['model']!='centroid' and r['mode']=='fit' and r['tau']==.2}) for k in ['score_sha','query_sha']])
    print('times',sum(read(H/(n+'.json'))['runtime'] for n in j['meta']['model_checkpoint']),j['meta']['runtime'])
if __name__=='__main__':main()
