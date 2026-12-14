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


def age_report(root):
    """Replay offers, isolating choices that also leave the loop optimum."""
    from transfer.study import METHODS
    here=process_time()
    p,rows=panel(root)
    groups=defaultdict(list)
    for (a,i,t,l,m),r in rows.items():
        if m not in ("armage","edgeage","loopage","reachage"):
            continue
        w=Orchard(p["namespace"],a,i,t,l)
        seen=[]
        class Observe(METHODS[m]):
            def step(self,x):
                actual=super().step(x)
                seen.append(self.deviates)
                return actual
        if w.life(Observe(6,w.k,w.v,w.seed))!=r:
            raise ValueError("Different active investigations")
        ticks=w.sites[w.cut:]
        moves=[int(r["tapes"][0][j]) for j in w.sites]
        table=w.changed if l=="new" else w.before
        loss=gaps(table,moves[w.cut-1],moves[w.cut:])
        lag=r["score"]["lag"]
        def rate(k):
            return 100*fmean(seen[j][k] for j in ticks)
        before=sum(loss[:lag+1])/len(ticks)
        during=sum(fee for j,fee in zip(ticks,loss,strict=True) if seen[j]["plain"])/len(ticks)
        extra=sum(fee for j,fee in zip(ticks,loss,strict=True) if seen[j]["loop"])/len(ticks)
        groups[t,l,m].append((rate("plain"),rate("loop"),before,fmean(loss)-before,during,extra))
    print("Task, law, policy; % non-greedy, % outside loop offers; cents through bill, later, non-greedy, outside loop")
    for k,z in groups.items():
        print(*k,*[round(fmean(col),3) for col in zip(*z,strict=True)])
    print(round(process_time()-here,3),"CPU seconds")


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("--age",action="store_true")
    args=cli.parse_args()
    (age_report if args.age else report)(args.root)
