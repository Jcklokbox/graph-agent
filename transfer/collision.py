"""Where did the paired actors first act differently on the same purchases?

Use a complete open directory from one evidence pack at a time. These
are path comparisons, not predictions of an unobserved payment.
"""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from transfer.market import Market
from transfer.panel import panel
from transfer.swap import Swap


def classify(x,y,j):
    a,b=x["tapes"]
    u,v=y["tapes"]
    first=next((i for i,(act,other) in enumerate(zip(a,u,strict=True)) if act!=other),len(a))
    if b[:first]!=v[:first]:
        raise ValueError("Same purchases received different bills")
    if first==len(a):
        return "identical"
    return "earlier" if first<j else "at" if first==j else "later"


def swap(p,rows):
    counts=Counter()
    for (area,i,t,l,m),r in rows.items():
        if m!="current":
            continue
        w=Swap(p["namespace"],area,i,t,l)
        clocks=[]
        step=contracts=0
        for j,e in enumerate(w._trials):
            step+=3+len(e.transit)
            if e.deferred and e.target!=e.echo:
                clocks.append(step-2)
            if j<w._cutoff or not e.deferred or contracts>=16:
                continue
            contracts+=1
            for arm in ("current","lastvow"):
                d=rows[area,i,t,l,arm]
                buy,take=(w.commands[a] for a in d["tapes"][0][step-2:step])
                outcome=("collected" if buy==take==w.actual[j].target else
                         "idle" if buy==2 else "wrong" if buy!=w.actual[j].target else "miss")
                which="aligned" if e.target==e.echo else "conflict"
                counts[area,l,arm,which,outcome]+=1
        for other,j in zip(("resident","loanonly"),clocks[:2],strict=True):
            q=rows[area,i,t,l,other]
            counts["contrast",l,other,classify(r,q,j)]+=1
    return counts


def market(p,rows):
    counts=Counter()
    for (a,i,t,l,m),r in rows.items():
        if m!="bearer":
            continue
        w=Market(p["namespace"],a,i,t,l)
        w.external(m,{},saved=r["tapes"])
        change=classify(r,rows[a,i,t,l,"current"],w.fork)
        counts[t,l,"vs-current",change]+=1
        counts[t,l,"vs-current",change,"collected"]+=int(r["score"]["first"]==100)
        counts[t,l,"vs-current",change,"loan"]+=int(r["extra"]["loan"]==100)
    return counts


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("path",type=Path)
    root=cli.parse_args().path
    plan,raw=panel(root)
    report={"swap":swap,"market":market}[plan["domain"]]
    for k,n in sorted(report(plan,raw).items()):
        print(*k,n)
