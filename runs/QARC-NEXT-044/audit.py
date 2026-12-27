"""Check primary sources in memory. No copyrighted PDFs are redistributed."""
import concurrent.futures as cf, hashlib,json,urllib.request,subprocess,shutil,re,datetime,sys
from pathlib import Path
base=Path(__file__).resolve().parent
def check(pair):
 k,url=pair
 try:
  with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0 (research bibliography check)'}),timeout=34) as f:
   pdf=f.read(24<<20)
  assert pdf.startswith(b'%PDF'), 'not a PDF'
  p=subprocess.run(['pdftotext','-enc','UTF-8','-','-'],input=pdf,capture_output=True,timeout=45,check=True)
  pages=p.stdout.decode('utf8').strip().split('\f')
  text=' '.join(pages)
  pages=[' '.join(t.split()) for t in pages]
  terms=['Theorem','Lemma','Proposition','Definition','Example','Algorithm','experiment','proof','Data sets','complexity']
  record=dict(id=k,url=url,sha256=hashlib.sha256(pdf).hexdigest(),size=len(pdf),pages=len(pages),extracted_characters=len(text),index={t:[i+1 for i,a in enumerate(pages) if t.lower() in a.lower()] for t in terms})
  print(k, len(pages),pages[0][:230].replace('\n',' '),flush=True)
  if len(sys.argv)>1:
   for j,a in enumerate(pages):
    print(*[f'{k} p{j+1} {m.group(0)[:150]}' for m in re.finditer(r'(?:Theorem|Proposition|Lemma|Definition) [0-9]+\b.{1,145}',a)][:2],sep='\n')
  return record
 except Exception as e:
  print(k,'failed',repr(e),flush=True)
  return dict(id=k,url=url,error=str(e))
if __name__=='__main__':
 with cf.ThreadPoolExecutor(4) as pool:
  out=list(pool.map(check,json.loads((base/'sources.json').read_text(encoding='utf8')).items()))
 report=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),sources=out)
 if len(sys.argv)==1:
  print(json.dumps(report,ensure_ascii=False,indent=1))
 elif sys.argv[1]=='snapshot' and not (base/'retrieval.json').exists():
  (base/'retrieval.json').write_text(json.dumps(report,ensure_ascii=False,indent=1)+'\n',encoding='utf8')
