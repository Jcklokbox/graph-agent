"""Audit lost offers on fixed histories, not a new competing policy.

Preserve every paid action, bill and probe. At transfer tickets only,
price alternative menus with the SAME action coin and actual current
frames. The first menu is chosen at the externally known test boundary;
flipping at the correct law is also privileged. No intervention is fed
back. Neither is an admissible agent.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
from random import Random

from transfer.invite import Invite,optimum
from transfer.meeting import Meet,Pair
from transfer.panel import panel
from transfer.prospect import Pocket


def roles(w):
    g,h,s,_,_,_,_,z,d=map(w.order.index,range(9))
    mem=(2+2*d+int(w.signs[d]>0))*9+z
    return ((w.delays[0],s,g,w.signs[g]),(w.delays[1],mem,h,w.signs[h]))


def match(qs,r):
    return tuple(any((q.lag,q.column,q.gate,q.polarity)==v for q in qs) for v in r)


def price(actor,links,reverse,coin):
    # Keep learned physical map and the actual memory at this ticket.
    # Flip just the first ordered nominated term when both gates apply.
    # For a joint projection |a+b|, either single reversal gives |a-b|.
    orig=actor.links,actor.columns,actor.cache
    bits,_,address,_=actor.pending
    try:
        actor.columns=tuple(sorted({q.column for q in links}|{q.gate for q in links if q.polarity}))
        actor.cache={}
        if reverse and len(links)==2 and all(q.polarity for q in links) and links[0].gate!=links[1].gate:
            actor.links=Pair(*links),links[1]
        else:
            actor.links=links
        # Only the forecast is intervened on; immediate offers stay put.
        bid=sum(q.quote(address) for q in links)+Pocket.gain(actor,bits)
        m=actor.bonus*((bid>0)-(bid<0))
        return 1 if 2*coin<1+m else -1
    finally:
        actor.links,actor.columns,actor.cache=orig


def replay(entry):
    namespace,key,row=entry
    a,i,t,law,name=key
    w=Invite(namespace,a,i,t,law)
    true=roles(w)
    result=Counter()

    class Observer:
        def __init__(self,*args):
            self.actor={"meet":Meet,"pocket":Pocket}[name](*args)

        def __deepcopy__(self,memo):
            return deepcopy(self.actor,memo)

        def learn(self,x):
            self.actor.learn(x)

        def step(self,x):
            subject=self.actor
            j=subject.steps
            if j==w.cut:
                self.first=subject.links
                result["complete_first"]=int(all(match(self.first,true)))
            if j<w.tickets[-64] or j not in w.trades:
                return subject.step(x)
            rng=Random(0)
            rng.setstate(subject.rng.getstate())
            coin=rng.random()
            choice=subject.step(x)
            right=optimum(w.stream[j][2:],law)
            one,two=match(subject.links,true)
            active=any(getattr(subject,"active",()))
            result.update(dict(n=1,one=int(one),two=int(two),joint=int(one and two),
                               active=int(active),paid=int(2*choice-1==right)))
            for label,links in (("current",subject.links),("first",self.first)):
                for word,reverse in (("add",False),("cross",True)):
                    alt=price(subject,links,reverse,coin)
                    if label=="current" and not reverse and name=="pocket" and alt!=2*choice-1:
                        raise ValueError("Ordinary price did not replay this command")
                    result[label+"_"+word]+=int(alt==right)
            return choice

    rebuilt=w.external(name,{name:Observer})
    if rebuilt!=row or result["n"]!=64:
        raise ValueError("Not a matching paid life")
    return name,law,result


def run():
    path=Path(os.environ.get("GA_OUTPUT",".run/offline"))/"meeting"
    source=(Path(__file__).parent/"results"/"meeting.json").read_bytes()
    if source!=(path/"summary.json").read_bytes():
        raise ValueError("Summary drift")
    p,cells=panel(path)
    jobs=[(p["namespace"],k,r) for k,r in cells.items() if k[-1] in ("pocket","meet")]
    total={m:{l:Counter() for l in p["laws"]} for m in ("pocket","meet")}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for m,l,values in pool.map(replay,jobs):
            total[m][l].update(values)
    return dict(source=sha256(source).hexdigest(),replayed=len(jobs),counts=total)


if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True))
