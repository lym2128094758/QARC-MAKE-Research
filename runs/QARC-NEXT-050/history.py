import sys,os,hashlib,json,time,zipfile,concurrent.futures
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from acquire import B,A,P,C,dh,Image,sha
def one(path):
 with Image.open(path) as im:
  im.draft('RGB',(5000,5000))
  return [sha(path.read_bytes()),dh(im)]
def main():
 t=time.time()
 files=sorted((P/'images').glob('*.jpg'))+[Path(json.loads(p.read_bytes())['file']) for p in sorted((A/'QARC-032-042/id-matched-v2').glob('*.json'))]+sorted((A/'QARC-NEXT-005/holdout-full/validation').glob('*.jpg'))+sorted((C/'media/jpg').glob('*.jpg'))
 assert len(files)>=12000,len(files)
 p=B/'known.json'
 if not p.exists():
  with concurrent.futures.ThreadPoolExecutor(4) as pool:
   v=list(pool.map(one,files))
  p.write_text(json.dumps(v))
 print('history',len(files),sha(p.read_bytes()),time.time()-t,flush=True)
 ids={int(row['id']) for row in json.loads((B/'coco/plan.json').read_bytes())};truth={i:set() for i in ids}
 with zipfile.ZipFile(C/'source/annotations_trainval2017.zip') as z:
  with z.open('annotations/instances_train2017.json') as f:
   buf=b''
   while b'"annotations": [' not in buf:buf+=f.read(4<<20)
   buf=buf.split(b'"annotations": [',1)[1].decode()
   dec=json.JSONDecoder();total=0
   while True:
    line=f.read(4<<20);buf+=line.decode()
    j=0
    while j<len(buf):
     while j<len(buf) and buf[j] in ' ,\r\n\t':j+=1
     if j>=len(buf) or buf[j]==']':break
     try:x,j=dec.raw_decode(buf,j)
     except ValueError:break
     total+=1
     if x['image_id'] in ids:truth[x['image_id']].add(x['category_id'])
    buf=buf[j:]
    if not line:break
   assert total==860001,total
 (B/'coco-labels.json').write_text(json.dumps({i:sorted(v) for i,v in truth.items()}))
 print('train annotations',total,len(truth),time.time()-t)
if __name__=='__main__':main()
