"""Single-process loopback lab. No uploaded media is saved."""
from http.server import BaseHTTPRequestHandler,HTTPServer
from urllib.parse import urlparse,parse_qs
from .vision import *
import io,webbrowser,argparse
class Handler(BaseHTTPRequestHandler):
 def send(self,n,b,mime='application/json'):
  self.send_response(n);self.send_header('Content-Type',mime+'; charset=utf-8');self.send_header('Content-Length',str(len(b)));self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff');self.end_headers();self.wfile.write(b)
 def do_GET(self):
  if self.path=='/':self.send(200,(H/'index.html').read_bytes(),'text/html')
  else:self.send(404,b'{}')
 def do_POST(self):
  base='127.0.0.1:'+str(self.server.server_port)
  if self.headers.get('Host')!=base or self.headers.get('Origin','http://'+base)!='http://'+base or self.headers.get('X-QARC')!='local':return self.send(403,b'{}')
  try:
   q=parse_qs(urlparse(self.path).query);m=q['mode'][0];b=int(q['budget'][0]);n=int(self.headers['Content-Length'])
   if m not in MODES or not 0<=b<=12 or not 0<n<=20*1024**2:raise ValueError('check image or budget')
   buf=self.rfile.read(n)
   from PIL import Image
   with Image.open(io.BytesIO(buf)) as im:im.verify()
   r=predict(io.BytesIO(buf),m,b)
   ledger=json.loads((H.parent/'runs/QARC-NEXT-093/ledger.json').read_bytes())
   match=next((x['rank'] for x in ledger if x.get('sha')==hashlib.sha256(buf).hexdigest()),None)
   r['known']={}
   if match is not None:
    data=json.load(gzip.open(H.parent/'runs/QARC-NEXT-093/visual.json.gz'))
    r['known']=next(a['known'] for a in data['rows'] if a['rank']==match)
   self.send(200,json.dumps(r,allow_nan=False).encode())
  except Exception as e:self.send(400,json.dumps({'error':type(e).__name__+': '+str(e)[:160]}).encode())
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=8769);p.add_argument('--no-browser',action='store_true');a=p.parse_args()
 with HTTPServer(('127.0.0.1',a.port),Handler) as server:
  url='http://127.0.0.1:'+str(server.server_port);print(url,flush=True)
  if not a.no_browser:webbrowser.open(url)
  server.serve_forever()
