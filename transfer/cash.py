"""On the exposed relay, separate not trying, not sharing and not persisting.

These are disjoint accounting categories over each changed life. Seeing
a bill does not mean the actor could tell it had changed; observation of
one payout does not reveal the rate or what another action would do.
"""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from journey.town import CASH, Town
from occasion.relay import SCHEDULE
from transfer.panel import panel


def inspect(case, scene, data):
    area,i,_,_,_ = case
    model = Town(SCHEDULE[area][1],12000+i,scene)
    tapes = data["tapes"]["town"][scene]
    model.cases(saved=tapes)
    h, c = model.spec.horizon, model.base.cut
    twin, live = tapes["steady"], tapes["shop"]
    first = next((t for t in range(c,h) if twin[h+t]!=live[h+t]),h)
    seen = set()
    counts = [0]*4
    for t in range(c,h):
        _,f = model.jobs[t]
        def rate(a):
            k,fee = model.order(f,a)
            return model.bump if k==1 else model.shop[k]+fee
        rates = [rate(a) for a in range(model.spec.k)]
        a = int(live[t])
        improved = model.order(f,a)[0] == 1
        if improved != (rates[a]==max(rates)) or (t==first and not improved):
            raise ValueError("Wrong target")
        if improved:
            counts[0] += 1
            seen.add(f)
        elif t < first:
            counts[1] += 1
        elif f not in seen:
            counts[2] += 1
        else:
            counts[3] += 1
    if sum(counts)!=h-c:
        raise ValueError("Missing exposure")
    return [100*n/(h-c) for n in counts] + [first-c,float(first==h)]


def report(root):
    plan, rows = panel(root)
    groups=defaultdict(list)
    for case,data in rows.items():
        for scene in CASH:
            groups[scene,case[-1]].append(inspect(case,scene,data))
    print("task method target missed-before missed-after-not-yet-bought-here missed-after-bought-here lag no-evidence")
    for mode in ("all",*CASH):
        for name in plan["methods"]:
            items = [row for scene in CASH if mode in (scene,"all") for row in groups[scene,name]]
            print(mode,name,*(round(fmean(v),2) for v in zip(*items,strict=True)))


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    report(**vars(cli.parse_args()))
