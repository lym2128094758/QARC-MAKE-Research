from pathlib import Path
from statistics import median
from collections import defaultdict
import csv
H=Path(__file__).resolve().parent
with (H/'medians.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow('source method n m_min m_max repeats median_build_ms median_solve_ms median_check_ms median_total_ms max_process_peak_MiB max_error'.split())
 for src in ['timings','final']:
  d=defaultdict(list)
  for x in csv.DictReader((H/(src+'.csv')).open()):
   d[x['method'],x['n'],x['m'] if x['method']=='regular' else None].append(x)
  for (method,n,_),rows in d.items():
   m=[int(y['m']) for y in rows]
   w.writerow([src,method,n,min(m),max(m),len(rows),*[round(1000*median(float(y[i]) for y in rows),6) for i in ['build_s','solve_with_certificate_s','check_s','total_s']],round(max(int(y['process_peak_bytes']) for y in rows)/2**20,3),max(float(y['error']) for y in rows)])
