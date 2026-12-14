"""Did an incumbent select a quote its own direct predictor contradicts?

Capture proposals before the outcome, check every actual paid tape.
This is not a rollout of the unused alternatives.
"""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from statistics import fmean

from graph_agent.revisit import _Views, _ties
from journey.town import CASH, Town
from occasion.relay import SCHEDULE
from transfer.direct import Tender
from transfer.panel import panel


class Observe(_Views):
    def read(self, raw, price):
        q, b, d = super().read(raw, price)
        self.alternatives = _ties([x+y for x,y in zip(q,b,strict=True)])
        return q,b,d


class Traced(Tender):
    def __init__(self,n,k,v,seed):
        super().__init__(n,k,v,seed)
        self.views = Observe(n-1,k)
        self.log = []

    def step(self,x):
        before = list(self.chosen)
        action = super().step(x)
        delta = [p-q for p,q in zip(self.chosen,before,strict=True)]
        if sum(delta)!=1 or min(delta)<0:
            raise ValueError("Invalid choice marker")
        self.log.append((action,delta.index(1),self.views.alternatives))
        return action


def measure(case, scene, data):
    area,i,_,_,_ = case
    model = Town(SCHEDULE[area][1],12000+i,scene)
    agents = []
    def build(*args):
        actor = Traced(*args)
        agents.append(actor)
        return actor

    tapes,_ = model.cases(make=build)
    if tapes != data["tapes"]["town"][scene] or len(agents)!=2:
        raise ValueError("Observation changed behavior")
    counts = Counter()
    for t,(a,source,direct) in enumerate(agents[1].log):
        if t < model.base.cut:
            continue
        _,f = model.jobs[t]
        def good(x):
            return model.order(f,x)[0]==1
        counts[source] += 1
        counts["matched"] += good(a)
        counts["direct"] += fmean(good(q) for q in direct)
        if not good(a) and all(good(q) for q in direct):
            counts["overrode"] += 1
        if good(a) and not any(good(q) for q in direct):
            counts["rescued"] += 1
    n = model.spec.horizon-model.base.cut
    if sum(counts[k] for k in (0,1,2))!=n:
        raise ValueError("No complete accounting")
    return [100*counts[k]/n for k in (0,1,2,"matched","direct","overrode","rescued")]


def report(root):
    _,rows = panel(root)
    print("scene n direct now later actual direct-readout rejected-target rescued-target")
    total = []
    for scene in CASH:
        values = [measure(c,scene,d) for c,d in rows.items() if c[-1]=="tender"]
        total.extend(values)
        print(scene,len(values),*(round(fmean(v),2) for v in zip(*values,strict=True)))
    print("all",len(total),*(round(fmean(v),2) for v in zip(*total,strict=True)))


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    report(**vars(cli.parse_args()))
