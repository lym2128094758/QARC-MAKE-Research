"""Pack signed shards or restore them to their exact paths without overwriting."""
import zipfile
from engine import *
def jobs(ds):
    yield 'base',0
    for j,s in enumerate(seeds):
        if j<10:
            if ds=='OI':yield 'crossfit5',s
            yield 'ensemble',s
            yield 'subset',s
            if ds=='FSD':yield 'upload',s
        yield 'random',s
        if ds=='OI':yield 'delete',s
def packages():
    for ds,ms in plan['datasets'].items():
        for m in ms:
            for f,s in jobs(ds):
                stem=f'{ds}-{m}/{f}-{s}'
                yield stem+'.json.gz',stem+'.sha256'
def bundle():
    p=H/'shards.zip';root=H/'shards'
    if not p.exists():
        with zipfile.ZipFile(p.with_suffix('.part'),'w',compression=zipfile.ZIP_DEFLATED) as z:
            for paths in packages():
                for name in paths:
                    z.writestr(zipfile.ZipInfo(name),(root/name).read_bytes())
        p.with_suffix('.part').replace(p)
    with zipfile.ZipFile(p) as z:
        assert len(z.namelist())==len(set(z.namelist()))==2*len(list(packages()))
        for name,chk in packages():
            raw=z.read(name)
            assert hashlib.sha256(raw).hexdigest()==z.read(chk).decode().strip()
            obj=json.loads(gzip.decompress(raw))
            assert obj['exit_status']=='PASS'
            for n in (name,chk):
                f=root/n
                if not f.exists():atomic(f,z.read(n))
                assert f.read_bytes()==z.read(n)
    print('pack/restore verified',len(list(packages())),digest(p))
if __name__=='__main__':bundle()
