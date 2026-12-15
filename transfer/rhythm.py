"""Do paid rules or mere repetitions veto an otherwise correct choice?

Measure one action only on each prefix, then restore the factual action.
The clock, cash and opportunity schedules never reach the actor.
"""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from math import log
from pathlib import Path
from statistics import fmean
import json
import os

from transfer.arrival import first
from transfer.settlements import Settlements
from transfer.panel import panel
from transfer.retarget import Retarget
from transfer.shadow import LogBank,LogCoin,stream
from transfer.tide import Tide
from transfer.tour import Tour


class Audit(Retarget):
    book_type=LogBank


def record(actor,dates,target):
    current=actor.last_decision.action
    long=int(2*actor.rng.last<1+actor.slow_mean)
    repeated=actor.book.normal.active
    supported=actor.book.evidence>log(16)
    paid=dates.earned()
    def switch(use):
        return (long if repeated and use else current)==target
    return dict(actual=current==target,slow=long==target,repeated=repeated,
                supported=supported,address=actor.book.subset is not None,
                settlements=paid,confirmed=switch(not supported),cleared=switch(paid),
                fix=switch(paid) and current!=target,harm=not switch(paid) and current==target,
                delayed=bool(actor.last_decision.delayed),plan=bool(actor.last_decision.access))


def market(w,tapes):
    n=w.off+512
    rows=first(w,*tapes[:2],n)
    state=w.start
    for j,(_,g,h,ok,_) in enumerate(rows):
        x=w.sensor(j,state,.5)
        a,b=int(tapes[0][j]),int(tapes[1][j])
        label=None
        if g!=h and w.wires["same"][j][h]!=w.wires["both"][j][h]:
            for k,at in (("before",w.on-512),("switch",w.on),("middle",w.off-512),("return",w.off)):
                if at<=j<at+512:
                    label=k
        yield label,(*x[:w.v],*x[w.v+1:]),a,b,a if ok else 1-a,label is not None
        state=w.advance(j,2*a-1,state)


def inspect(args):
    kind,src,case,r=args
    if kind=="tide":
        w=Tide(src,*case[:-1])
        v,seed,n=w.v,w.seed,14
        lines=market(w,r["tapes"])
        expected=w.off+512
    else:
        w=Tour(src,*case[:-1])
        v,seed,n=w.out.v,w.out.seed,13
        lines=stream(w,r["tapes"])
        expected=5248
    actor=Audit(n,2,v,seed)
    actor.rng=LogCoin(seed)
    dates=Settlements(actor.horizon)
    last=.5
    data=defaultdict(list)
    for j,(key,bits,a,b,target,test) in enumerate(lines):
        x=(*bits[:v],last,*bits[v:])
        if j:
            actor.learn(x)
        if actor.step(x)!=a:
            raise ValueError(f"Factual action changed {case} {j}")
        if test and target is not None:
            data[key].append(record(actor,dates,target))
        _,signed,address,mean=actor.pending
        dates.issue((*actor.links,*actor.loans),address,signed,mean)
        dates.settle(b)
        last=b
    if actor.steps+1!=expected:
        raise ValueError("History length drift")
    for label,rows in data.items():
        score=label+"_conflict" if kind=="tide" else label
        if abs(100*fmean(row["actual"] for row in rows)-r["score"][score])>1e-6:
            raise ValueError("Wrong query")
    if kind=="desk":
        data["pooled"]=[row for rows in data.values() for row in rows]
    return case[2] if kind=="tide" else "short",expected,data


def measure(root,workers=6):
    args=[]
    for task in ("tide","desk"):
        p,cells=panel(root/task)
        for k,r in cells.items():
            if k[-1]!="retarget" or task=="tide" and k[3]!="carry":
                continue
            args.append((task,p["namespace"],k,r))
    if len(args)!=64:
        raise ValueError("Wrong roster")
    n=0
    values=defaultdict(list)
    with ProcessPoolExecutor(workers) as pool:
        for name,expected,data in pool.map(inspect,args):
            n+=expected
            for label,rows in data.items():
                values[name+"_"+label].append({k:fmean(x[k] for x in rows) for k in rows[0]})
    rates={}
    for label,group in values.items():
        if len(group)!=(32 if label.startswith("short_") else 8):
            raise ValueError("Incomplete groups")
        rates[label]={k:round(100*fmean(row[k] for row in group),4) for k in group[0]}
    if len(rates)!=26:
        raise ValueError("Missing case")
    return dict(cases=len(args),steps=n,rates=rates)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,default=Path(os.getenv("GA_OUTPUT",".")))
    print(json.dumps(measure(cli.parse_args().root),sort_keys=True))
