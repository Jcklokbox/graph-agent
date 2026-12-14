"""Which comparison did MixedRace actually use in each P12 intervention?

Recompute only the two query pages from the same bought actions. The
vocabulary is frozen at tick 128, the page at a given word changes
only after a paid visit to that word and the exploration stream advances
by one fixed triple per action. Demand each of the eight recorded final
choices, including invitations. These labels are evaluator-only.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from random import Random
from statistics import fmean
from time import process_time

from graph_agent.revisit import _ties
from transfer.cross import Cross
from transfer.panel import panel
from transfer.race import Page,races
from transfer.shelves import DIGITS


def rows(w,record):
    (actions,bills),edits = (record["tapes"][x] for x in ("paid","edits"))
    if w.evaluate([actions,bills],edits)["branch_ticks"]!=record["score"]["branch_ticks"]:
        raise ValueError("Wrong intervention")
    _,pairs = races(w.inputs[:128],True,True)
    pages = [Page(w.k,len(pairs)) for j in (0,1)]
    rng = Random(w.seed)
    def triple():
        return rng.random(),rng.randrange(w.k),rng.random()

    def signs(when):
        def latest(group):
            return max(when.get(x,-1) for x in group)
        return [latest(u)>latest(v) for u,v in pairs]

    by_tick = {w.checks[r["u"]][1]:r for r in edits}
    def marker(ask):
        i = pages[ask].best
        if i is None:
            return "none"
        pair = pairs[i]
        if w.correct_pair(pair,ask):
            return "true"
        if any(w.words[7,s] in event for event in pair for s in (0,1)):
            return "query"
        return "other"

    when = {}
    for t in range(len(actions)):
        draw,offer,x = triple()
        if t in w.queries:
            _,source,_,_ = w.queries[t]
            if t in by_tick:
                edit = by_tick[t]
                u = edit["u"]
                v,q,lane = w.checks[u]
                if u==v:
                    extra = Random()
                    extra.setstate(rng.getstate())
                    draw,offer,x = extra.random(),extra.randrange(w.k),extra.random()
                ok,greedy,conflict,cf_greedy = [],[],[],[]
                for (c,d,s),choice in zip(product((0,1),repeat=3),edit["edits"],strict=True):
                    times = {**prefix,w.words[c,1-lane]:u-.5*(u==v),w.words[d,lane]:v}
                    times.update({w.inputs[k]:k for k in range(u,v) if k!=u})
                    times.update({w.inputs[k]:k for k in range(v+1,q)})
                    proposal = _ties(pages[s].quote(signs(times)))
                    preferred = proposal[int(x*len(proposal))]
                    prediction = offer if draw<.10 else preferred
                    if prediction!=int(choice[-1]):
                        raise ValueError("Partial replay disagrees with recorded action")
                    target = w.actions[d if w.law=="recent" or s==lane else c]
                    ok.append(prediction==target)
                    greedy.append(preferred==target)
                    if c!=d:
                        conflict.append(prediction==target)
                        cf_greedy.append(preferred==target)
                labels = tuple(sorted(map(marker,(0,1))))
                yield labels, all(ok), all(greedy), fmean(conflict), fmean(cf_greedy), draw<.10
            pages[source].learn(signs(when),int(actions[t]),DIGITS.index(bills[t])/(w.coins or 10))
        if t in w.checks:
            prefix = when.copy()
        when[w.inputs[t]] = t


def report(root):
    start = process_time()
    p,data = panel(root)
    out = defaultdict(list)
    for (area,i,task,law,name),record in data.items():
        if name=="mixed":
            world = Cross(p["namespace"],area,i,task,law)
            out[task,law].extend(rows(world,record))
    for group,seen in sorted(out.items()):
        print(*group,Counter(q[0] for q in seen))
        for mark in ("both_true","query","other","all"):
            subset = [r[1:] for r in seen if mark=="all" or mark==(
                "both_true" if r[0]==("true","true") else "query" if "query" in r[0] else "other")]
            if subset:
                print(" ",mark,len(subset),*[round(100*fmean(c),2) for c in zip(*subset,strict=True)])
    print(round(process_time()-start,3),"CPU seconds")


if __name__ == "__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    report(**vars(cli.parse_args()))
