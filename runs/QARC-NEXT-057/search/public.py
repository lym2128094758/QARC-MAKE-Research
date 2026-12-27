"""Read only public release/metadata endpoints. Never use credentials or follow private sharing links."""
import urllib.request,urllib.parse,hashlib,concurrent.futures,subprocess,os,sys,json,time,re
from pathlib import Path
H=Path(__file__).resolve().parent
names=['Deep-FlowQuiet/CASM','lym2128094758/QARC-MAKE-Research']
def query(url):
 rec={'url':url};req=urllib.request.Request(url,headers={'User-Agent':'QARC-public-asset-review'})
 try:
  with urllib.request.urlopen(req,timeout=16) as f:
   b=f.read(3000000);rec.update(code=f.status,sha256=hashlib.sha256(b).hexdigest(),n=len(b))
   if 'api.github.com' in url:
    v=json.loads(b);rec['entries']=len(v)
    if 'releases' in url:rec['assets']=[a['name'] for x in v for a in x['assets'] if '007' not in a['name']]
    if 'forks' in url:rec['forks']=[x['full_name'] for x in v]
   else:
    rec.update(no_releases=b'there aren\xe2\x80\x99t any releases here' in b.lower() or b'there aren&#39;t any releases here' in b.lower(),tags=len(set(re.findall(rb'/releases/tag/([^"?#]+)',b))),no_forks=b'no forks' in b.lower())
 except Exception as e:rec.update(error=type(e).__name__,code=getattr(e,'code',None))
 return rec
if __name__=='__main__':
 u=[f'https://{host}/{name}/{page}' for name in names for host in ['api.github.com/repos','github.com'] for page in (['releases?per_page=100','forks?per_page=100'] if host.startswith('api') else ['releases','forks'])]
 with concurrent.futures.ThreadPoolExecutor(3) as ex:rows=list(ex.map(query,u))
 for r in rows:print(r['url'],r['code'],r.get('entries'),r.get('no_releases'),r.get('tags'),r.get('no_forks'))
 out=dict(requests=rows,web_search={'file_query':'"scores601_crossfit_1000.npz" OR "m4_m5_l0_results.json" OR "candidate_rankings_41620.csv"','mirror_query':'"Deep-FlowQuiet/CASM" MAKE QARC experiment openimages archive Zenodo','returned':0,'limitation':'No indexed result returned; public endpoints only. CLI has no authenticated account.'})
 (H/'public.json').write_text(json.dumps(out,indent=1))