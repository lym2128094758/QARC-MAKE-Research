"""Bind this run to the frozen protocol and the previous audited solver."""
import json
from pathlib import Path
import sys

RUN=Path(__file__).resolve().parent
P3=RUN.parent/"QARC-NEXT-003"
P4=RUN.parent/"QARC-NEXT-004"
P2=RUN.parent/"QARC-NEXT-002"
sys.path.insert(0,str(P4))
from common import (SCALE,TAUS,Scores,digest,dump,inputs,lattice,paired,paired_draws,read_csv,read_rows,
                    save_rows,top4,trial,audit_pick,reference,marginal)
from diagnose import seed_for

LOCK=json.loads((RUN/"protocol.json").read_bytes())


def checked(path,key):
    got=digest(path)
    if LOCK["input_sha256"][key]!=got:
        raise ValueError(f"frozen SHA-256 mismatch: {key}")
    return got
