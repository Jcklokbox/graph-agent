"""Repeat a paid Market life and its P41 interventions using only public files.

PYTHONPATH=development python -B -S -m transfer.witness
Choose another exposed calendar with --area rain --index 3.

The vector contains SHA-256 digests, not tapes. It is in the same
product order and canonical encoding used by the committed summary.
Verifying it enables a single regenerated cell to be checked against
that summary without asking the owner for the other 383 trajectories.
"""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from time import monotonic

from transfer.compact import FoldedBearer
from transfer.market import Market
from transfer.riddle import inspect
from transfer.study import canonical

RESULTS=Path(__file__).parent/"results"


def index(report,hashes):
    plan=report["plan"]
    if sha256(canonical(hashes)).hexdigest()!=report["evidence"]:
        raise ValueError("Digest vector does not reproduce the registration")
    cases=product(*(plan[k] for k in ("areas","calendars","tasks","laws","methods")))
    entries=dict(zip(cases,hashes,strict=True))
    if len(entries)!=report["cells"]:
        raise ValueError("Unexpected or missing cell")
    return entries


def historical():
    money=(RESULTS/"market.json").read_bytes()
    charged=json.loads((RESULTS/"market-cost.json").read_bytes())
    if not charged or any(r["summary_sha256"]!=sha256(money).hexdigest() for r in charged):
        raise ValueError("Summary does not match the cost record")
    report=json.loads(money)
    evidence=json.loads((RESULTS/"market-digests.json").read_bytes())
    intervention=json.loads((RESULTS/"riddle.json").read_bytes())
    if intervention["market"]!=report["evidence"]:
        raise ValueError("Intervention used another population")
    return report,index(report,evidence),intervention


def attest(area,i):
    start=monotonic()
    report,entries,second=historical()
    namespace=report["plan"]["namespace"]
    case=(area,i,"later","recall","bearer")
    w=Market(namespace,*case[:4])
    row=w.external("x",{"x":FoldedBearer})
    digest=sha256(canonical([[report["key"],*case],row])).hexdigest()
    if digest!=entries[case]:
        raise ValueError("Folded policy did not reproduce this paid life")
    checked=monotonic()
    r=inspect((namespace,area,i,row["tapes"]))
    old,=[x for x in second["data"] if (x["area"],x["index"])==(area,i)]
    def stable(data):
        return {k:v for k,v in data.items() if k not in ("prefix_cpu","cpu")}
    if canonical(stable(old))!=canonical(stable(r)):
        raise ValueError("Prefix or intervention did not reproduce")
    print("Open Market:",area,i,"delayed payment, Recall")
    print(len(entries),"digests match the public summary; one regenerated life:",digest)
    print(row["score"]["turns"],"paid actions; repeated prefix:",r["prefix"])
    print("Deposit in role order, NOT a new receipt. Columns: 00 01 10 11 (cue, display)")
    print("Wanted                                         0  0  1  1")
    for k in ("original","sham","moved","count","rhythm","edges"):
        print(f"{k:>43}    "+"  ".join(str(x) for x in r["first"][k]))
    print("Actual marker (first flag, words):",r["marker"]["original"])
    print("Cited bit changed deposit:",bool(r["causal"]),"unused:",bool(r["control"]))
    print(f"Paid replay {checked-start:.2f} s; interventions {monotonic()-checked:.2f} s")


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--area",choices=("ink","rain"),default="ink")
    cli.add_argument("--index",type=int,choices=range(8),default=0)
    args=cli.parse_args()
    attest(args.area,args.index)
