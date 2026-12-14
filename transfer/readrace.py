"""Evaluate an explicitly privileged price readout on already paid actions.

Give the evaluator the correct temporal contrast, not to the learner.
Proposals are captured before each reward. Never present an unused
proposal as a paid rollout. The empirical support score is intended
for debugging the marker competition only.
"""
from argparse import ArgumentParser
from collections import defaultdict
from math import log
from pathlib import Path
from statistics import fmean

from graph_agent.revisit import _ties
from transfer.panel import panel
from transfer.race import Price,races
from transfer.shelves import Shelves, DIGITS


def inspect(w,row):
    actions,bills = row["tapes"]
    if w.life(saved=row["tapes"])["score"]!=row["score"]:
        raise ValueError("Old price drift")
    _,keys = races(w.inputs[:128],True,True)
    possible = [any(w.correct_pair(pair,j) for pair in keys) for j in (0,1)]
    pooled = [Price(w.k) for _ in (0,1)]
    separate = [[Price(w.k),Price(w.k)] for _ in (0,1)]
    records = []
    for t,(j,ask,recent,own) in w.queries.items():
        signal = recent if w.law=="recent" else own
        a = int(actions[t])
        u,v = separate[ask]
        current = separate[ask][signal]
        if j>=w.cut and own!=recent:
            penalty = log(max(1,len(keys)))
            support = u.active+v.active-max(pooled[ask].active,u.passive+v.passive)
            target = w.actions[signal]
            wins = _ties(current.values())
            records.append((possible[ask],support>penalty,
                            (target in wins)/len(wins),a==target))
        value = DIGITS.index(bills[t])/(w.coins or 10)
        current.observe(a,value)
        pooled[ask].observe(a,value)
    return [100*fmean(v) for v in zip(*records,strict=True)]


def report(root):
    p,rows = panel(root)
    groups=defaultdict(list)
    print("Area, role: correct mark available, clears fee, directly named readout, action (conflict %)")
    for (area,i,t,law,name),row in rows.items():
        if name=="mixed":
            w=Shelves(p["namespace"],area,i,t,law)
            groups[area,law].append(inspect(w,row))
    for group,z in groups.items():
        print(*group,*(round(fmean(v),2) for v in zip(*z,strict=True)))


if __name__ == "__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    report(**vars(cli.parse_args()))
