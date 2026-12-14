"""Track where prior donor rejections actually came from. Run on open tapes only."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import process_time

from transfer.challenge import _World
from transfer.swap import Swap
from transfer.reply import Reply
from transfer.panel import panel


def trial(item):
    started=process_time()
    (ns,a,i,t,l),saved=item
    w=Swap(ns,a,i,t,l)
    actor=Reply(6,3,w.vi,w._seed)
    lane=_World(w.actual)
    x=w.frame(lane.start(),lane)
    history=defaultdict(list)
    previous=None
    for step,(u,r) in enumerate(zip(*saved["tapes"],strict=True)):
        here=("cue","road","purchase" if w._trials[lane.i].deferred else "direct","claim")[lane.stage]
        v=actor.step(x)
        if v!=u:
            raise ValueError("Incorrect action")
        event=None
        if actor.check is not None:
            key,rare,old,midpoint=actor.check
            j=key[0]
            loc=actor.pages[actor.address]
            rows=loc.test.rows[j]
            counts=[r.total-1 for r in rows]
            event=(here,min(counts),max(counts))
        if step==w.fork:
            success=int(w.commands[v]==w._trials[lane.i].target)
            votes=[] if event is None else history[actor.check[0]]
            if event is not None and (sum(.95**j*z for j,(_,z) in enumerate(votes[::-1]))<0)!=actor.blocked:
                raise ValueError("Inconsistent ledger")
            return dict(block=actor.blocked,has=event is not None,ok=success,
                        votes=votes,steps=step+1,cpu=process_time()-started)
        x=w.frame(lane.step(w.commands[v]),lane)
        if x[w.vi]!=r:
            raise ValueError("Incorrect price")
        if actor.awaiting is not None:
            key,sign,d=actor.awaiting
            history[key].append((previous,sign*(d+r)))
        actor.learn(x)
        previous=event
    raise ValueError("No conflict")


def read(path):
    p,rows=panel(path)
    work=[((p["namespace"],a,i,t,l),r) for (a,i,t,l,m),r in rows.items() if l=="recall" and m=="reply"]
    with ProcessPoolExecutor(4) as pool:
        traces=list(pool.map(trial,work))
    print("Recipients: supported, blocked, correct",Counter((t["has"],t["block"],t["ok"]) for t in traces))
    for flag in (True,False):
        z=[t["votes"] for t in traces if t["has"] and t["block"]==flag]
        print("blocked",flag,len(z),"recipients",sum(bool(q) for q in z),"with prior votes")
        print("paid votes: location, unseen side, positive",
              Counter((site,rare==0,v>0) for hist in z for ((site,rare,old),v) in hist))
        print("recipients under proposal: first split evidence only",
              Counter(sum(value for (site,rare,old),value in hist if not rare)<0 for hist in z))
    print("Exact checks through first choice",sum(t["steps"] for t in traces),"CPU",sum(t["cpu"] for t in traces))


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("path",type=Path)
    read(cli.parse_args().path)
