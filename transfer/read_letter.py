"""Reproduce two open lives and see how a disagreement becomes visible.

PYTHONPATH=development python -B -S -m transfer.read_letter
No external tapes. The generator and payer labels are used after learning,
never as part of the learner. Positions are one-based in the printout.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic
from itertools import product

from transfer.postmark import Postmark,FORK
from transfer.study import canonical,METHODS
from transfer.witness import index

RESULTS=Path(__file__).parent/"results"


def registration():
    data=(RESULTS/"postmark.json").read_bytes()
    costs=json.loads((RESULTS/"postmark-cost.json").read_bytes())
    if not costs or any(row["summary_sha256"]!=sha256(data).hexdigest() for row in costs):
        raise ValueError("Unverified summary")
    report=json.loads(data)
    entries=index(report,json.loads((RESULTS/"postmark-digests.json").read_bytes()))
    return report,entries


def compare(u,v,x,y):
    if u.frames!=v.frames or u.coins!=v.coins or u.responses.keys()!=v.responses.keys():
        raise ValueError("Different instruments")
    if x[2]!=y[2]:
        raise ValueError("Different early readings")
    def difference(a,b):
        return next((j for j,(e,f) in enumerate(zip(a,b,strict=True)) if e!=f),len(a))
    first=difference(x[1],y[1])
    action=difference(x[0],y[0])
    if first>=len(x[1]):
        if action!=first:
            raise ValueError("Changed before any information")
    elif first not in u.responses or u.responses[first]==v.responses[first] or action<=first:
        raise ValueError("Impossible distinction")
    tail=[]
    gap=[t for t in sorted(u.responses) if t>=u.offer]
    for j,t in enumerate(gap,1):
        def row(w,r):
            return r[0][t],r[1][t],str(w.responses[t])
        tail.append((j,t+1,*row(u,x),*row(v,y)))
    return first,action,tail


def present(i,screen,method):
    start=monotonic()
    report,entries=registration()
    p=report["plan"]
    worlds=[]
    lives=[]
    print("Open display:",screen,"calendar",i,"policy",method)
    print("Registered digest vector verified:",len(entries),"cells.")
    for law in ("stamp","recent"):
        case=("set",i,screen,law,method)
        w=Postmark(p["namespace"],*case[:4])
        row=w.external(method,METHODS)
        h=sha256(canonical([[report["key"],*case],row])).hexdigest()
        if entries[case]!=h:
            raise ValueError("Different life")
        print(f"{law:>8} {h}")
        worlds.append(w)
        lives.append(row["tapes"])
    u,v=worlds
    x,y=lives
    first,action,tail=compare(u,v,x,y)
    print("First delayed offer: four copies, source/pause coin pairs 00 01 10 11.")
    print("Pair                          "+"  ".join(str(a)+str(b) for a,b in FORK))
    print("Best by earlier sign (Stamp)  "+"   ".join(str(a^u.polarity) for a,b in FORK))
    print("Best by latest sign (Recent)  "+"   ".join(str(b^u.polarity) for a,b in FORK))
    print("Paired policy, both branches  "+"   ".join(x[2]))
    print("Actual paid interactions. Desired commands shown to evaluator only.")
    print("visit step    Stamp: cmd bill best   Recent: cmd bill best")
    for j,t,a,b,c,d,e,f in tail:
        print(f"{j:>5} {t:>4}             {a}    {b}    {c}             {d}    {e}    {f}")
    def label(t):
        return t+1 if t<len(x[0]) else "never"
    print("First changed bill:",label(first),"first changed action:",label(action))
    print(f"Two complete histories and 24 shadow moves, {monotonic()-start:.3f} s.")

def contrast(u,v,x,y):
    f,a,z=compare(u,v,x,y)
    if f==len(x[1]):
        return 0,0,0
    for j,t,c,b,r,d,e,s in z:
        step=t-1
        if step>f and r!=s:
            both=c==r and d==s
            isolated=both and a==step and x[1][f+1:step]==y[1][f+1:step]
            return 1,int(both),int(isolated)
    return 0,0,0


def survey(path):
    from transfer.panel import panel
    p,rows=panel(path)
    for name in p["methods"]:
        numbers=[]
        for area,i,screen in product(*(p[k] for k in ("areas","calendars","tasks"))):
            def case(law):
                return (Postmark(p["namespace"],area,i,screen,law),
                        rows[area,i,screen,law,name]["tapes"])
            (u,x),(v,y)=case("stamp"),case("recent")
            numbers.append(contrast(u,v,x,y))
        valid,both,isolated=map(sum,zip(*numbers,strict=True))
        print(f"{name:>10}: {valid} next conflicts | both right {both} | only one bill differed {isolated}")


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--index",type=int,choices=range(12),default=0)
    cli.add_argument("--screen",choices=("blink","rain"),default="rain")
    cli.add_argument("--method",choices=("lagmark","lastmark","formed"),default="lastmark")
    cli.add_argument("--from-open",type=Path,help="read all existing open Postmark tapes instead")
    a=cli.parse_args()
    if a.from_open:
        survey(a.from_open)
    else:
        present(a.index,a.screen,a.method)
