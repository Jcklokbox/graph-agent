"""Read Binding's two levels on actual paid Gate queries.

No second policy collects rewards here. Price predictions compared
with the teaching signal are diagnostic proposals under the same
recorded actions; the selected policy must reproduce the final command.
"""
from argparse import ArgumentParser
from collections import defaultdict
from math import log
from pathlib import Path
from random import Random
from statistics import fmean
from time import process_time

from graph_agent.revisit import _ties
from transfer.binding import Binding, evidence
from transfer.gate import Gate
from transfer.panel import panel
from transfer.race import races
from transfer.quotient import pack
from transfer.shelves import DIGITS


def trace(w,r):
    actions,bills = r["tapes"]
    mask,pairs = races(w.inputs[:128],False,True)
    rng = Random(w.seed)
    since,bindings = {},{}
    number = defaultdict(int)
    for t,word in enumerate(w.inputs[:-1]):
        draw,offer,x = rng.random(),rng.randrange(w.k),rng.random()
        if t in w.queries:
            phase,role,cues = w.queries[t]
            index = pack(word)
            if mask is not None:
                index = min(index,index^mask)
            page = bindings.setdefault(index,Binding(w.k,len(pairs)))
            def when(event):
                return max(since.get(item,-1) for item in event)
            signs = [when(u)>when(v) for u,v in pairs]
            actual = page.read(word)
            if phase in ("test","lesson"):
                if t<128:
                    raise ValueError("Diagnostic before dictionary is frozen")
                teacher = w.actions[cues[-1] if w.law[0]=="L" else w.focal]
                needed = w.wants(t)
                def paid(p):
                    proposals = _ties(p.quote(signs))
                    return offer if draw<.10 else proposals[int(x*len(proposals))]
                if mask==w.mask and paid(actual)!=int(actions[t]):
                    raise ValueError("Partial update disagrees with recorded command")
                number[phase,role]+=1
                if mask==w.mask:
                    delta = sum(map(evidence,page.own.values()))-evidence(page.common)-log(2)
                    yield phase,role,number[phase,role],dict(
                        split=actual is not page.common, active=actual.best is not None,
                        local=paid(page.own[word])==needed, common=paid(page.common)==needed,
                        selected=paid(actual)==needed, copying=paid(actual)==teacher,
                        positive=delta>0, invited=draw<.10)
                else:
                    yield phase,role,number[phase,role],None
            page.learn(word,signs,int(actions[t]),DIGITS.index(bills[t])/(w.coins or 10))
        since[word] = t


def report(root):
    then = process_time()
    p,rows = panel(root)
    table,allrows = defaultdict(list),defaultdict(list)
    for (a,i,t,law,name),r in rows.items():
        if t!="axis" or name!="binding":
            continue
        w=Gate(p["namespace"],a,i,t,law)
        group = "shared" if law[0]==law[1] else "opposite"
        for phase,role,j,item in trace(w,r):
            if phase!="test":
                continue
            if j==1 and role:
                allrows[a].append(item is not None)
            if item is not None:
                stage = "first" if j==1 else "2-4" if j<=4 else "5-12" if j<=12 else "late"
                table[group,role,stage].append(item)
    print("paired fraction",[(a,round(fmean(z),3)) for a,z in allrows.items()])
    print("on those only: role 1=trainee, 0=teacher")
    for k,z in table.items():
        print(*k,len(z),*(f"{key}:{100*fmean(r[key] for r in z):.2f}" for key in z[0]))
    print(round(process_time()-then,3),"CPU seconds")


if __name__ == "__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    report(**vars(cli.parse_args()))
