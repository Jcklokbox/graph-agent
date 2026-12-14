"""Two distinct checks: fixed-history marker dilution and new command uptake."""
from argparse import ArgumentParser
from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import fmean

from transfer.challenge import Challenge, _World, FORK
from transfer.panel import panel
from transfer.race import Page
from transfer.study import METHODS
from transfer.weave import Weave


def highest_lead(page):
    return max(u.active+v.active-max(page.pooled.active,u.passive+v.passive)
               for u,v in page.rows)-page.fee


def readings(w,xrow):
    actions=xrow["tapes"]["actions"]
    payments=xrow["tapes"]["payments"]
    world=_World(w._trials)
    x=world.start()
    for t,a in enumerate(actions):
        yield t,world.i,world.stage,x,a
        x=world.step(a)
        if payments[t]!=x[-1]:
            raise ValueError("Bad charge")


def dilution(path):
    p,rows=panel(path)
    for name in ("weave","twobills"):
        history=[]
        for (area,i,t,l,m),entry in rows.items():
            if name!=m:
                continue
            w=Challenge(p["namespace"],area,i,t,l)
            readings0=list(readings(w,entry))
            basic=Weave(6,3,5)
            basic.pairs=tuple(combinations(dict.fromkeys(x[:5] for *_,x,_ in readings0[:128]),2))
            books={}
            paid=entry["tapes"]["payments"]
            for step,j,stage,x,a in readings0:
                if j>=w._cutoff:
                    break
                key=x[:5]
                if stage==FORK and not w._trials[j].deferred:
                    if key not in books:
                        books[key]=[Page(3,len(basic.pairs)),Page(3,len(basic.pairs))]
                    signs=basic.signs(key)
                    if paid[step+1]!=.50:
                        raise ValueError("Non-constant payment")
                    for page,r in zip(books[key],(paid[step],(paid[step]+.5)/2),strict=True):
                        page.learn(signs,a,r)
                basic.last[key]=step
            if len(books)!=2:
                raise ValueError("Incomplete direct context")
            for pair in books.values():
                history.append([(int(page.best is not None),highest_lead(page)) for page in pair])
        print(name,len(history),"address histories: order on, mean evidence net of fee")
        for i in range(2):
            print("raw" if not i else "diluted",sum(h[i][0] for h in history),
                  round(fmean(h[i][1] for h in history),3))


def direction(path):
    p,rows=panel(path)
    stats={m:Counter() for m in ("order","induct","question","dictate")}
    for (area,i,t,l,m),entry in rows.items():
        if m not in stats:
            continue
        w=Challenge(p["namespace"],area,i,t,l)
        actor=METHODS[m](6,3,5,w._seed)
        previous=None
        for step,j,stage,x,a in readings(w,entry):
            if previous is not None:
                actor.learn(x)
            previous=a
            if a!=actor.step(x):
                raise ValueError("Unexpected choice")
            if j==w._cutoff and stage==FORK:
                trial=w._trials[j]
                if not trial.deferred:
                    raise ValueError("Not a transfer choice")
                conflict=trial.target!=trial.echo
                s=stats[m]
                s[conflict,"count"]+=1
                s[conflict,"imported"]+=actor.imported
                s[conflict,"directed"]+=actor.directed
                s[conflict,"cue"]+=a==trial.target
                s[conflict,"directed-cue"]+=actor.directed and a==trial.target
                s[conflict,"won"]+=entry["score"]["first_collected"]
                break
    print("first purchase: count, imported, directed, correct, directed correct, won")
    for m,s in stats.items():
        for bits in (False,True):
            print(m,"conflict" if bits else "same",
                  *[s[bits,k] for k in ("count","imported","directed","cue","directed-cue","won")])


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("dilution","direction"))
    cli.add_argument("path",type=Path)
    a=cli.parse_args()
    {"dilution":dilution,"direction":direction}[a.mode](a.path)
