"""Where do already observed four-way decisions break?

Only the scorer computes informed alternatives. Never let them enter
a learned state. Require exact reproduction of the paid primary and
every branch with the actual settings first.
"""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import copy
import json
import os
from math import sqrt
from pathlib import Path
from time import process_time

from graph_agent.revisit import _ties
from transfer.parcel import Parcel
from transfer.stamp import Stamp
from transfer.panel import panel
from transfer.study import canonical


def replay(item):
    start=process_time()
    (ns,a,i,t,l),saved=item
    positions=[]
    recorded=[]
    class Read(Parcel):
        def fork(self,actor,j,bill,pair):
            positions.append((j,pair,self.cycles[j][1]))
            try:
                return super().fork(actor,j,bill,pair)
            finally:
                positions.pop()

    world=Read(ns,a,i,t,l)
    class ReadOnly(Stamp):
        def step(self,x):
            if not positions or self.now!=positions[-1][2]:
                return super().step(x)
            j,pair,step=positions[-1]
            rng=copy(self.rng)
            result=super().step(x)
            # This disposable copy sees no further inputs.
            rng.random()
            rng.randrange(self.k)
            draw=rng.random()
            def pick(value):
                actions=_ties(value)
                return actions[int(draw*len(actions))]
            key,_,bits=self.pending
            entry=self.pages[key].ledger[self.billing]
            if pick(self.quote)!=result or key!=world.words[0]:
                raise ValueError("Lost the actual decision")
            k=entry.trial.best
            live=entry.plain if k is None else entry.slots[bits[k]]
            ages=live.pooled.missed
            bonus=[.04*sqrt(t) for t in ages]
            ages[:]=[0]*self.k
            immediate=entry.quote(bits,True,False)
            total=entry.quote(bits,True,True)
            future=[y-r for y,r in zip(total,immediate,strict=True)]
            prev=int(saved["tapes"][0][world.cycles[j-1][1]])
            if prev!=entry.plain.previous:
                raise ValueError("Earlier purchase not carried across orders")
            ready=world.available(prev)
            good=world.wants(pair[0] if world.first else pair[1])
            correct=good if ready else world.c
            exact=[.25 if b==world.c else (.95 if ready else .45) if b==good else .05
                   for b in range(self.k)]
            next_best=[.9*(.95 if b==world.c else .45) for b in range(self.k)]
            def combine(left,right):
                return pick([s+t for s,t in zip(left,right,strict=True)])
            if combine(exact,next_best)!=correct:
                raise ValueError("Bad analytical control")
            choices=dict(actual=result,quiet=pick(total),greedy=pick(immediate),
                         price=combine(exact,future),follow=combine(immediate,next_best),
                         price_age=combine([min(1.,e+x) for e,x in zip(exact,bonus,strict=True)],future))
            recorded.append((ready,{n:y==correct for n,y in choices.items()}))
            return result

    now=world.external("stamp",{"stamp":ReadOnly})
    if canonical(now)!=canonical(saved) or len(recorded)!=8 or sum(x for x,_ in recorded)!=4:
        raise ValueError("Changed observations, grade, order or probes")
    return l,recorded,now["score"]["turns"],now["score"]["probe_moves"],process_time()-start


def read(path,jobs=4):
    plan,rows=panel(path)
    tasks=[((plan["namespace"],a,i,t,l),r) for (a,i,t,l,m),r in rows.items() if m=="stamp"]
    values={l:Counter() for l in plan["laws"]}
    steps=probe=0
    spent=0.
    with ProcessPoolExecutor(jobs) as pool:
        for law,recorded,n,b,s in pool.map(replay,tasks):
            spent+=s
            steps+=n
            probe+=b
            for name in recorded[0][1]:
                counts=values[law]
                for title,flag in (("all",None),("ready",True),("depleted",False)):
                    z=[(c["actual"],c[name]) for state,c in recorded if flag in (None,state)]
                    counts[f"{name}/{title}"]+=all(y for x,y in z)
                    counts[f"{name}/{title}/fixed"]+=sum((not x) and y for x,y in z)
                    counts[f"{name}/{title}/lost"]+=sum(x and (not y) for x,y in z)
    print(json.dumps(dict(lives=len(tasks),steps=steps,probe_moves=probe,cpu_s=spent,values=values),sort_keys=True))


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("path",type=Path,nargs="?",default=Path(os.environ.get("GA_OUTPUT",".run/offline"))/"parcel")
    read(cli.parse_args().path)
