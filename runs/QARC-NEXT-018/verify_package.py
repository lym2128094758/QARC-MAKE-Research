"""Verify the distribution in the working tree, index or a named commit."""
from pathlib import Path
import hashlib,sys,subprocess as sp
H=Path(__file__).resolve().parent
R=H.parents[1]
rel=(H/'SHA256SUMS').relative_to(R).as_posix()
def data(p):
    if len(sys.argv)==1: return (R/p).read_bytes()
    ref='' if sys.argv[1]=='--index' else sys.argv[1]
    return sp.check_output(['git','show',ref+':'+p],cwd=R)
files={}
for line in data(rel).decode('utf8').splitlines():
    code,p=line.split('  ',1)
    if not p.startswith(('paper/internal-v2/','runs/QARC-NEXT-018/')) or '..' in Path(p).parts or p in files:
        raise ValueError(p)
    if hashlib.sha256(data(p)).hexdigest()!=code: raise ValueError('Digest mismatch: '+p)
    files[p]=code
if len(sys.argv)>1:
    args=['ls-files'] if sys.argv[1]=='--index' else ['ls-tree','-r','--name-only',sys.argv[1]]
    paths=set(sp.check_output(['git','-c','core.quotepath=false',*args,'-z','--','paper/internal-v2','runs/QARC-NEXT-018'],cwd=R).decode('utf8').strip('\0').split('\0'))
    if set(files)|{rel}!=paths:raise RuntimeError('unlisted or missing files')
print('SHA256 verified',len(files),'files, target',sys.argv[1:] or ['checkout'])
