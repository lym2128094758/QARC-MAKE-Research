from pathlib import Path
import hashlib,urllib.request,os,shutil,json,time
A=Path(os.environ.get('QARC_ASSETS','E:/QARC-Research-Assets'))/'QARC-LONG-002/C'
A.mkdir(exist_ok=True,parents=True)
H=Path(__file__).resolve().parent
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,x):p.write_bytes((json.dumps(x,ensure_ascii=False,indent=1)+'\n').encode())
if __name__=='__main__':
    out=[]
    for uri in ['3.0/WNdb-3.0.tar.gz','glosstag-files/WordNet-3.0-glosstag.tar.bz2']:
        url='https://wordnetcode.princeton.edu/'+uri
        target=A/uri.split('/')[-1]
        if not target.is_file():
            tmp=target.with_suffix('.partial')
            try:
                with urllib.request.urlopen(url,timeout=120) as r,tmp.open('wb') as f:
                    shutil.copyfileobj(r,f)
                    assert int(r.headers.get('Content-Length',f.tell()))==f.tell()
                tmp.replace(target)
            except Exception as exc:
                print(uri,type(exc).__name__,str(exc)[:120],flush=True);continue
        out.append(dict(url=url,bytes=target.stat().st_size,sha=sha(target)))
        print(out[-1],flush=True)
    assert len(out)==2
    if (H/'sources.json').exists():assert json.loads((H/'sources.json').read_bytes())==out
    else:save(H/'sources.json',out)
