"""Where did the opportunity cost occur?

Per action regret uses only the evaluator's known expected prices
and the actual sequence. Before includes the first differing bill,
since it was unavailable at action time. Invitations are exogenous
and include coincidences with the greedy command. These are costs
where they occurred, NOT a counterfactual intervention on exploration.
"""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from random import Random
from statistics import fmean
from time import process_time

from transfer.orchard import Orchard, gaps
from transfer.panel import panel


def partition(w,row,scripted):
    actual = row["tapes"][0]
    choices = [int(actual[t]) for t in w.sites]
    cut,lag = w.cut,row["score"]["lag"]
    post = choices[cut:]
    losses = gaps(w.changed,choices[cut-1],post)
    if fmean(losses)!=row["score"]["fee"]:
        raise ValueError("Changed regret")
    invited = []
    if scripted:
        rng=Random(w.seed)
        for t in range(len(actual)):
            test,offer = rng.random(),rng.randrange(w.k)
            rng.random()
            if test<.1 and int(actual[t])!=offer:
                raise ValueError("Invitation was not honored")
            invited.append(test<.1)
    values = []
    for step in (0,1):
        for action in (0,1):
            values.append(sum(fee for j,fee in enumerate(losses)
                              if (j>lag)==step and bool(scripted and invited[w.sites[cut+j]])==action)/len(post))
    return values


def report(root):
    then=process_time()
    p,rows = panel(root)
    parts=defaultdict(list)
    for (a,i,t,l,m),r in rows.items():
        if l!="new":
            continue
        w=Orchard(p["namespace"],a,i,t,l)
        parts[t,m].append(partition(w,r,m in ("flat","here","there","path")))
        if (a,i,t)==("coin",3,"release") and m in ("there","flat"):
            v=r["score"]
            print("example",m,*(v[k] for k in ("lag","fee","after","rest")))
    print("Task, policy; through first differing bill (other, invited), later (other, invited)")
    for k,z in parts.items():
        print(*k,*[round(fmean(col),3) for col in zip(*z,strict=True)])
    print(round(process_time()-then,3),"CPU seconds")


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    report(**vars(cli.parse_args()))
