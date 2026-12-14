"""Explain failed first transfers from the two query pages of P15.

Only the scorer sees which event is a query, what its symbols mean,
or what the true ties are. No hypothetical success is paid. Compare
the selected command with the recorded one, including exploration.
"""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from random import Random
from time import process_time

from graph_agent.revisit import _ties
from transfer.binding import command_support
from transfer.flip import Flip
from transfer.notation import Rewrite
from transfer.panel import panel
from transfer.race import races
from transfer.shelves import DIGITS


def first(w,row):
    actions,bills = row["tapes"]
    mask,pairs = races(w.inputs[:128],False,True)
    if mask!=w.mask:
        return ("unpaired",)
    def color(x):
        return frozenset(w.words[x,j] for j in range(2))
    def marker(i):
        if i is None:
            return "none"
        group = {frozenset(item) for item in pairs[i]}
        if group=={color(0),color(1)}:
            return "L"
        if group=={color(w.focal),color(7)}:
            return "F"
        return "proxy"

    previous = {}
    rng = Random(w.seed)
    game = Rewrite(w.k,len(pairs))
    def latest(group):
        return max(previous.get(item,-1) for item in group)
    by_name = {marker(i):i for i in range(len(pairs))}
    unknown,receiver = [],0
    for t,word in enumerate(w.inputs[:-1]):
        invite,offer,x = rng.random(),rng.randrange(w.k),rng.random()
        if t in w.queries:
            stage,role,cues = w.queries[t]
            signs = [latest(u)>latest(v) for u,v in pairs]
            chosen = game.read(word)
            if role:
                own = game.own[word]
                if stage=="test":
                    if t<128:
                        raise ValueError("Dictionary not yet frozen")
                    def command(page):
                        choices = _ties(page.quote(signs))
                        return offer if invite<.1 else choices[int(x*len(choices))]
                    recorded = command(chosen)
                    if int(actions[t])!=recorded:
                        raise ValueError("Partial reading did not reproduce the paid choice")
                    a,b = by_name.get("L"),by_name.get("F")
                    unequal = None if a is None or b is None else abs(
                        command_support(own,a)-command_support(own,b))>1e-12
                    return (marker(chosen.best),marker(game.best),marker(own.best),
                            tuple(unknown),unequal,invite<.1,recorded==w.wants(t))
                for tag in ("L","F"):
                    if tag in by_name:
                        u,v = pairs[by_name[tag]]
                        if latest(u)==latest(v):
                            unknown.append((receiver,tag))
                receiver += 1
            game.learn(word,signs,int(actions[t]),DIGITS.index(bills[t])/(w.coins or 10))
        previous[word] = t
    raise ValueError("Missing test")


def report(root):
    then = process_time()
    p,rows = panel(root)
    grouped = Counter()
    for area in p["areas"]:
        for i in p["calendars"]:
            for law in ("LL","FF"):
                x = {m:all(rows[area,i,t,law,m]["score"]["first"] for t in p["tasks"])
                     for m in ("mark","rewrite")}
                w = Flip(p["namespace"],area,i,p["tasks"][0],law)
                one = first(w,rows[area,i,p["tasks"][0],law,"rewrite"])
                grouped[(law,"unpaired" if len(one)==1 else bool(one[3]),x["mark"],x["rewrite"])]+=1
    print("Law, initial tie, Mark success on both, Rewrite success on both",grouped)
    for task in p["tasks"]:
        outcomes=Counter()
        for (area,i,t,law,m),r in rows.items():
            if t==task and law[0]==law[1] and m=="rewrite":
                w=Flip(p["namespace"],area,i,t,law)
                result=first(w,r)
                outcomes[(law,*result)]+=1
        print(task,"law, used, shared, local, unresolved signs, unequal supports, invitation, correct")
        print(outcomes)
    print(round(process_time()-then,3),"CPU seconds")


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    report(**vars(cli.parse_args()))
