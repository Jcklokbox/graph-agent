"""Read-only purchase availability on previous Swap tapes.

Do not play new actions or give the reader's result to any actor.
This is a decomposition on a fixed policy history, not the implied
return from taking a different action.
"""
from argparse import ArgumentParser
from collections import Counter
from math import log
from pathlib import Path
from time import process_time

from graph_agent.revisit import _Site
from transfer.current import Extension
from transfer.challenge import _World
from transfer.panel import panel
from transfer.swap import Swap


def inspect(path):
    start=process_time()
    p,rows=panel(path)
    counts=Counter()
    turns=0
    for (area,i,t,l,m),r in rows.items():
        if m!="context" or l!="recall":
            continue
        w=Swap(p["namespace"],area,i,t,l)
        world=_World(w.actual)
        ledger=Extension(6,w.k,w.vi,w._seed)
        positions={}
        x=w.frame(world.start(),world)
        for tick,(a,y) in enumerate(zip(*r["tapes"],strict=True)):
            key=(*x[:w.vi],*x[w.vi+1:])
            if key not in positions:
                positions[key]=_Site(5,3,[])
            entry,bits=ledger.open(key)
            if tick==w.fork:
                link=ledger.borrow(key,bits)
                counts["fork"]+=1
                counts["eligible"]+=positions[key].log_odds>log(9)
                counts["own order"]+=entry.ledger[entry.origin].trial.best is not None
                counts["any donor"]+=any(q.proposal() is not None for q in ledger.prices.values())
                if link:
                    column,arms,_,_,new=link
                    counts["loan"]+=1
                    counts["novel"]+=new
                    counts["correct"]+=w.commands[arms[bits[column]]]==w._trials[w.dispute].target
                break
            ledger.pending=key,a,bits
            x=w.frame(world.step(w.commands[a]),world)
            if x[w.vi]!=y:
                raise ValueError("Payment mismatch")
            ledger.learn(x)
            positions[key].observe_exit(a,(*x[:w.vi],*x[w.vi+1:]))
            turns+=1
    print(dict(counts),turns,"paid observations",round(process_time()-start,3),"CPU s")


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("path",type=Path)
    inspect(cli.parse_args().path)
