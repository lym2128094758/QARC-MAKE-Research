"""Package only committed deliverables. Run from the research branch; archives never include themselves."""
from pathlib import Path
import csv,hashlib,io,json,re,subprocess as sp,sys,zipfile
H=Path(__file__).resolve().parent;R=H.parents[1]
P='paper/internal-v2/';M='runs/QARC-NEXT-018/';L='runs/QARC-LONG-002/';Z='runs/QARC-NEXT-030/'
PACK=['QARC_MAKE_完整科研审查包.zip','QARC_MAKE_核心精简审查包.zip']
def git(*cmd):return sp.check_output(['git',*cmd],cwd=R)
def sha(x):return hashlib.sha256(x).hexdigest()
def tree(ref):
    rows=git('ls-tree','-r','-z',ref,'--',P,M,L,Z).strip(b'\0').split(b'\0')
    paths={z.split(b'\t')[1].decode():z.split(b'\t')[0].split()[-1].decode() for z in rows}
    p=sp.Popen(['git','cat-file','--batch'],cwd=R,stdin=sp.PIPE,stdout=sp.PIPE)
    data={}
    for k,v in paths.items():
        p.stdin.write((v+'\n').encode());p.stdin.flush()
        head=p.stdout.readline().split();size=int(head[-1]);assert head[0].decode()==v
        data[k]=p.stdout.read(size);assert p.stdout.read(1)==b'\n'
    p.stdin.close();assert p.wait()==0
    return data
def validate(data):
    for k,x in data.items():
        assert len(x)<95*2**20 and Path(k).suffix not in ['.npz','.mp3','.wav','.jpg','.pt','.npy','.safetensors','.pkl','.pth','.env']
        if k.endswith(('.py','.tex','.ps1','.md','.csv','.json','.log','.txt','.err','.bib')):
            s=x.decode('utf8')
            assert not re.search(r'(?i)([a-z]:[\\/]+users[\\/]+[^\\/\s]+|ghp_[a-z0-9]{25,}|github_pat_\w+|sk-[a-z0-9]{28,}|-----BEGIN PRIVATE KEY-----)',s),k
        if k.endswith(('.zip','.docx')):
            with zipfile.ZipFile(io.BytesIO(x)) as z:
                assert z.testzip() is None and all(not p.startswith('/') and '..' not in Path(p).parts for p in z.namelist())
def bundle(path,d):
    with zipfile.ZipFile(path,'w') as z:
        for k,x in sorted(d.items()):
            info=zipfile.ZipInfo(k);info.compress_type=zipfile.ZIP_DEFLATED;z.writestr(info,x)
        z.writestr(zipfile.ZipInfo('SHA256SUMS'),''.join(sha(x)+'  '+k+'\n' for k,x in sorted(d.items())))
def verify(raw):
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        lines=z.read('SHA256SUMS').decode().splitlines()
        assert len(lines)+1==len(z.namelist())==len(set(z.namelist()))
        for line in lines:
            a,b=line.split('  ',1);assert sha(z.read(b))==a
        return len(lines)
def compact(k):
    if k.startswith(P):return not k.endswith('.png')
    if k.startswith(M):return k.endswith(('.md','.py','.csv','.gz','.json','.log'))
    if k.startswith(L):return k.endswith(('.csv','.md','.json','.txt','.py','.lock','.ps1','.gz','.zip')) and not '/verification/' in k
    return k.endswith('.md') or k.endswith('.csv') or k.endswith('.json')
def release(ref):
    d=tree(ref)
    for fn in PACK+['release-checksums.txt']:d.pop(Z+fn,None)
    validate(d)
    assert len([k for k in d if k.startswith(Z) and re.search(r'/[0-9]{2}_',k)])==31
    for name in ['案卷说明.txt']:
        d[name]='从 runs/QARC-NEXT-030/README.md 开始。查阅论文请打开 paper/internal-v2/QARC-018-zh.pdf。原始媒体、权重和完整模型读数不分发。复验旧数据依赖完整 Git 历史和合法缓存。精简版保留主要结果和机器证据，外链资料需从指定研究分支补齐。'.encode()
    out=[]
    for name,files in zip(PACK,[d,{k:v for k,v in d.items() if compact(k) or k=='案卷说明.txt'}]):
        assert L+'C/WORDNET-LICENSE.txt' in files
        bundle(H/name,files);data=(H/name).read_bytes()
        print(name,'verified',verify(data),'files',len(data),'bytes')
        out.append(sha(data)+'  '+name)
    (H/'release-checksums.txt').write_bytes(('\n'.join(out)+'\n').encode())
def verify_ref(ref):
    d=tree(ref);validate(d)
    for line in d[Z+'release-checksums.txt'].decode().splitlines():
        code,k=line.split('  ',1)
        assert code==sha(d[Z+k]);print(k,verify(d[Z+k]),code)
    with zipfile.ZipFile(io.BytesIO(d[Z+PACK[0]])) as z:
        for name,x in d.items():
            if name in [Z+k for k in PACK+['release-checksums.txt']]:continue
            assert z.read(name)==x,name
    assert d[P+'QARC-018-zh.pdf']==d[Z+'22_中文论文第二版.pdf']
    assert d[P+'QARC-018-zh.docx']==d[Z+'中文论文第二版.docx']
    assert not git('diff','--name-only','b137973',ref,'--','paper/internal-v1','runs/QARC-NEXT-007','runs/QARC-NEXT-017')
    files=git('diff','--name-only','-z','b137973',ref).decode().strip('\0').split('\0')
    assert all(f.startswith((P,M,L,Z)) for f in files)
    print('PASS',len(d),'scoped tracked blobs, match complete archive; old 007/017/v1 unchanged')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    if sys.argv[1]=='make':release('HEAD')
    else:verify_ref(sys.argv[1])
