"""Information actually bought, as assessed by an informed outside reader.

The reader knows the change point, correct cue and the two possible
prices. It never sees the unpaid coin. Its certainty must not enter the
learner or be counted as a detected change.
"""
from argparse import ArgumentParser
from math import log
from pathlib import Path
from statistics import median
from time import process_time

from transfer.panel import panel
from transfer.rotation import Rotation


def evidence(world,tapes):
    tape,bills,_=tapes
    bills=bytes.fromhex(bills)
    new,old=(.45,.95) if world.dependent else (.95,.45)
    points=0.
    horizon=len(world.cycles)-world.cut
    seen=ready=first=worked=horizon
    asked=restored=0
    for j in range(world.cut,len(world.cycles)):
        phase=j-world.cut
        _,q,z=world.cycles[j]
        previous=int(tape[world.cycles[j-1][1]])
        choice=int(tape[q])
        if choice==world.c:
            first=min(first,phase)
        if choice!=world.wants(z):
            continue
        if previous==world.c:
            if phase:
                worked=min(worked,phase)
                restored+=1
            continue
        seen=min(seen,phase)
        asked+=1
        paid=bills[world.mail[q]]
        if world.coins:
            points+=paid*log(new/old)+(world.coins-paid)*log((1-new)/(1-old))
        else:
            if paid!=round(100*new):
                raise ValueError("Wrong direct grade")
            points=float("inf")
        if points>=log(9):
            ready=min(ready,phase)
    return dict(horizon=horizon,first=first,worked=worked,restored=restored,seen=seen,asked=asked,
                ready=ready,enough=ready<horizon,proof=points>=log(9))


def describe(rows):
    print("n",len(rows),"medians first restore/return, ask # and when, threshold at, #restored",
          *(median(r[k] for r in rows) for k in ("first","worked","asked","seen","ready","restored")))
    print("counts: no restore-then-harvest, no test, <9:1, finish below, early evidence, early still low",
          sum(not r["restored"] for r in rows),sum(not r["asked"] for r in rows),
          sum(not r["enough"] for r in rows),sum(not r["proof"] for r in rows),
          sum(r["ready"]<32 for r in rows),sum(r["ready"]<32 and r["low"] for r in rows))


def inspect(path):
    start=process_time()
    plan,rows=panel(path)
    for method in ("sustain","stamp"):
        if method not in plan["methods"]:
            continue
        for law in ("onset","release"):
            result=[]
            for (a,i,t,l,m),saved in rows.items():
                if m!=method or l!=law:
                    continue
                w=Rotation(plan["namespace"],a,i,t,l)
                row=evidence(w,saved["tapes"])
                result.append(dict(row,area=a,low=saved["score"]["late"]<(55 if l=="onset" else 80)))
            print(method,law,"all / low late income")
            describe(result)
            subset=[r for r in result if r["low"]]
            if subset:
                describe(subset)
            for a in plan["areas"]:
                print(" ",a,end=" ")
                describe([r for r in result if r["area"]==a])
    print("CPU s",process_time()-start)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("path",type=Path)
    inspect(cli.parse_args().path)
