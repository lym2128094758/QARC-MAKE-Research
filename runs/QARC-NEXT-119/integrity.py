from pathlib import Path
import hashlib,re
R=Path(__file__).resolve().parents[2]
D=R/'research/core-breakthrough-001'
rows=(D/'SHA256SUMS.txt').read_text(encoding='utf8').splitlines()
for row in rows:
 sha,name=row.split('  ',1)
 if hashlib.sha256((R/name).read_bytes()).hexdigest()!=sha:raise ValueError(name)
links=0
for p in [*D.glob('*.md'),*(R/'runs'/f'QARC-NEXT-{i:03}/README.md' for i in range(97,121))]:
 for name in re.findall(r'\]\(([^)]+)\)',p.read_text(encoding='utf-8-sig')):
  if name.startswith(('https:','http:','#')):continue
  if not (p.parent/name).exists():raise FileNotFoundError((p,name))
  links+=1
print('PASS SHA256',len(rows),'relative links',links)
