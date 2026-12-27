"""Check public bibliography endpoints. Preserve status, never interpret denial as full text."""
import concurrent.futures,urllib.request,urllib.error,re,csv
from pathlib import Path
H=Path(__file__).resolve().parent
s=(H.parents[1]/'paper/internal-v1/README.md').read_text(encoding='utf8')
urls=re.findall(r'\]\((https://[^\s]+?)\)\.',s)
assert len(urls)==20
def check(u):
    for method in ('HEAD','GET'):
        try:
            with urllib.request.urlopen(urllib.request.Request(u,method=method,headers={'User-Agent':'QARC-reference-check/1.0'}),timeout=10) as r:
                return [u,r.status,method,r.headers.get_content_type()]
        except Exception as exc:
            fail=str(getattr(exc,'code',type(exc).__name__))
    return [u,fail,method,'not verified by client']
with concurrent.futures.ThreadPoolExecutor(5) as pool:
    result=list(pool.map(check,urls))
print('URLs',len(result),'exceptions',[r[:2] for r in result if r[1]!=200])
with (H/'links.csv').open('w',encoding='utf8',newline='') as f:
    w=csv.writer(f,lineterminator='\n');w.writerow(['url','status','method','content_type']);w.writerows(result)
