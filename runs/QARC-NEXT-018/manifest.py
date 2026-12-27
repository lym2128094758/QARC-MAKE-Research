"""Regenerate v2 package hashes from staged blobs, never from working-tree CRLF."""
import hashlib,subprocess as sp
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[1]
paths=sp.check_output(['git','ls-files','-z','--','runs/QARC-NEXT-018','paper/internal-v2'],cwd=R).decode().strip('\0').split('\0')
data=[]
for p in sorted(paths):
    if p.endswith('/SHA256SUMS'):continue
    x=sp.check_output(['git','show',':'+p],cwd=R)
    data.append(hashlib.sha256(x).hexdigest()+'  '+p)
(H/'SHA256SUMS').write_bytes(('\n'.join(data)+'\n').encode())
print(len(data),'objects')
