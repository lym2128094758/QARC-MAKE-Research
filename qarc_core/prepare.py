"""Download the pinned, publicly distributed CLIP weight only on explicit invocation."""
from .vision import *
import urllib.request,shutil
dest=ASSETS/'public-rebuild-v1/weights/ViT-B-32.pt';dest.parent.mkdir(parents=True,exist_ok=True)
if not dest.exists():
 tmp=dest.with_suffix('.partial')
 with urllib.request.urlopen('https://openaipublic.azureedge.net/clip/models/'+WEIGHT+'/ViT-B-32.pt',timeout=120) as r,tmp.open('wb') as f:shutil.copyfileobj(r,f)
 with tmp.open('rb') as f:
  if hashlib.file_digest(f,'sha256').hexdigest()!=WEIGHT:raise ValueError('unexpected model file')
 tmp.rename(dest)
with dest.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==WEIGHT
print('checkpoint verified')
