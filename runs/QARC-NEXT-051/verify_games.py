"""Verify all claimed improvements using two distributions, without calling LP or family solver."""
from pathlib import Path
import json,gzip,csv,math,collections
H=Path(__file__).resolve().parent
if not __debug__:raise RuntimeError()
for tag in ['045','050']:
 rows=list(csv.DictReader((H/(tag+'-marginal.csv')).open()))
 cert={(int(v['index']),len(v['q']),v['b']):v for v in map(json.loads,gzip.open(H/(tag+'-certificate.gz')))}
 assert len(cert)==sum(int(x['improve']) for x in rows)
 for x in rows:
  k=int(x['k']);key=(int(x['index']),k,int(x['b']))
  assert int(x['lower'])==int(x['upper']) and int(x['lower'])>0
  if key not in cert:assert abs(float(x['minimax_norm'])-float(x['uniform_norm']))<1e-7;continue
  z=cert.pop(key);M=z['opt'];assert len(set(M))==len(M)==int(x['upper'])
  assert all(0<=m<2**k and m.bit_count()==int(x['r']) for m in M)
  def value(w,ext):
   assert min(w)>=-1e-8 and len(w)==len(M) and abs(sum(w)-1)<1e-7
   p=[sum(v for i,v in zip(M,w) if i>>j&1) for j in range(k)]
   return ext(sum((1-a if m>>j&1 else a) for j,a in enumerate(p)) for m in M)/k
  assert abs(value(z['primal'],max)-float(x['minimax_norm']))<1e-7
  assert abs(value(z['dual'],min)-float(x['minimax_norm']))<1e-7
  assert value([1/len(M)]*len(M),max)>float(x['minimax_norm'])+1e-9
 assert not cert
 print(tag,len(rows),'coverage',collections.Counter((x['k'],x['improve']) for x in rows))
