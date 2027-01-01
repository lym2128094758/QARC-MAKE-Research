"""Acquire only after explicit scoring approval. This script never touches Open Images test."""
import csv,hashlib,json,urllib.request
from pathlib import Path
D=Path(__file__).resolve().parent
def acquire(out_dir):
 out=Path(out_dir);out.mkdir(parents=True,exist_ok=True); rows=list(csv.DictReader((D/"visual-queue.csv").open(encoding="utf8")))
 for r in rows:
  p=out/(r["image_id"]+".jpg")
  if p.exists():continue
  try:
   urllib.request.urlretrieve(r["primary_url"],p); print(r["rank"],r["image_id"],hashlib.sha256(p.read_bytes()).hexdigest())
  except Exception as e: print(r["rank"],r["image_id"],"FAILED",repr(e))
if __name__=="__main__": acquire(D/"media")
