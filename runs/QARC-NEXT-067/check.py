"""Offline guards for the literature tables and two non-equivalence examples."""
from pathlib import Path
from fractions import Fraction as F
import csv, hashlib, json


root = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("assertions must be enabled")

def table(name):
    with (root / name).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.reader(stream))
    assert all(len(r)==len(rows[0]) and all(r) for r in rows)
    return rows[1:]

refs, claims = table("literature.csv"), table("matrix.csv")
keys = {r[0] for r in refs}
assert len(keys)==len(refs)
assert all(r[5].startswith("https://") and r[-2] in list("ABCDEF") for r in refs)
assert all(set(c[2].split())<=keys and c[1] in list("ABCDEF") for c in claims)
topics = {int(k) for r in refs for k in r[-4].split(",")}
assert topics == set(range(1,36))

acts = [set(i) for i in ["12","13","14","15","23"]]
def potential(law):
    assert sum(law)==1
    return [sum(prob*len(a^b) for prob,b in zip(law,acts,strict=True)) for a in acts]
signed = [F(u,5) for u in [-1,-1,2,2,3]]
assert min(signed)<0 and potential(signed)==[F(12,5)]*5
p = [F(u,2) for u in [1,1,0,0,0]]
q = [F(u,4) for u in [0,0,1,1,2]]
assert min(p+q)>=0 and max(potential(p))==min(potential(q))==2
# For singleton actions the mean distance to the three basis vectors at z
# equals 1+sum(z)/3; cube minimum at 0 and simplex minimum at its centroid.
def distances(z):
    return [1+sum(z)-2*v for v in z]
assert max(distances([0]*3))==1
assert max(distances([F(1,3)]*3))==F(4,3)
print(json.dumps(dict(records=len(refs), comparisons=len(claims), topic_index=len(topics),
    signed_potential=potential(signed), upper=potential(p), lower=potential(q),
    cube_radius=1, simplex_radius="4/3",
    sha256={f.name:hashlib.sha256(f.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
            for f in [root/'literature.csv', root/'matrix.csv',Path(__file__)]}),
    default=str,indent=2))
