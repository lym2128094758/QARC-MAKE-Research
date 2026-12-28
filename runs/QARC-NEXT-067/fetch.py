"""Optional online source audit. Reports hashes, never saves PDFs or client metadata."""
import csv, io, json, hashlib, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import requests, pypdf

root = Path(__file__).resolve().parent

def inspect(row):
    key,url = row[0],row[5]
    if key in {"GL","BR"}:
        return {"key":key,"mode":"bibliography_only"}
    out = dict(key=key, url=url, attempts=[])
    for attempt in range(2):
        try:
            x=requests.get(url, timeout=(6,16))
            x.raise_for_status()
            if not x.content.startswith(b"%PDF"):
                raise ValueError("not a PDF")
            pdf=pypdf.PdfReader(io.BytesIO(x.content))
            out.update(sha256=hashlib.sha256(x.content).hexdigest(), pages=len(pdf.pages),
                       bytes=len(x.content), status=x.status_code)
            return out
        except Exception as exc:
            out["attempts"].append(type(exc).__name__)
            if not attempt:
                time.sleep(1)
    return out

if __name__=="__main__":
    with (root/"literature.csv").open(encoding="utf-8-sig",newline="") as f:
        items=list(csv.reader(f))[1:]
    with ThreadPoolExecutor(max_workers=3) as pool:
        print(json.dumps(list(pool.map(inspect,items)),indent=2))

