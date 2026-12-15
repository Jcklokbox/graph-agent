"""Turn one forecasted sign upside down, without changing a paid choice.

A diagnostic on fixed, open histories. The analyst knows the physical
destination of the switch; the learner does not. Only the valuation of
the NEXT paid opportunity is intervened on, not the present command,
sensing, memory, map, later forecasts, fitted quotes or choice coin.
One fictitious fork never becomes an input to a later decision.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import copy,deepcopy
from hashlib import sha256
import json
from random import Random

from transfer.encoded import Encoded
from transfer.exhibit import entry
from transfer.forkprice import Fork
from transfer.passage import Passage
from transfer.switchboard import source
from transfer.visible import Preview
from transfer.witness import canonical


def edit(word,j,treatment):
    if treatment=="keep" or word[j] is None:
        return word
    value=-word[j] if treatment=="invert" else None
    return word[:j]+(value,)+word[j+1:]


def shadow(actor,j,treatment,coin):
    test=copy(actor)
    test.cache={}
    price=test.next_price

    def intervene(a,b):
        return price(edit(a,j,treatment),edit(b,j,treatment))

    test.next_price=intervene
    bits,_,address,_=actor.pending
    bid=sum(q.quote(address) for q in actor.links)+test.gain(bits)
    m=test.bonus*((bid>0)-(bid<0))
    return int(2*coin<1+m)


def audit(job):
    study,case=job
    report,digest=entry(study,case)
    area,i,task,law,name=case
    world=Encoded if study=="encoded" else Passage
    w=world(report["plan"]["namespace"],area,i,task,law)
    j=w.order.index(11)
    ending=384 if study=="encoded" else 544
    start=w.tickets[ending-96]
    stop=w.tickets[ending]
    tally={"conflict":Counter(),"agreement":Counter()}

    class Reader:
        def __init__(self,*args):
            self.policy=Preview(*args)

        def learn(self,x):
            self.policy.learn(x)

        def __deepcopy__(self,memo):
            return deepcopy(self.policy,memo)

        def step(self,x):
            p=self.policy
            at=p.steps
            if at not in w.trades or not start<=at<stop:
                return p.step(x)
            _,_,d,k,z,t,mark=w.stream[at]
            u,c=w.extra[at],w.cues[at]
            correct=int(d*(z if mark else t)*source(w.price(at),k,u,c)>0)
            rng=Random(0)
            rng.setstate(p.rng.getstate())
            coin=rng.random()
            paid=p.step(x)
            state=p.rng.getstate()
            store=p.cache.copy()
            if paid!=shadow(p,j,"keep",coin):
                raise ValueError("No-op intervention moved a choice")
            inverted=shadow(p,j,"invert",coin)
            hidden=shadow(p,j,"hide",coin)
            if p.cache!=store or p.rng.getstate()!=state:
                raise ValueError("Diagnostic changed the policy")
            bits=p.pending[0]
            predicted=bool(p.map.edges) and all(
                p.map.advance(bits,a)[j]==w.signs[j]*c for a in (-1,1))
            selected=any(isinstance(q,Fork) and q.test==j for q in p.links)
            row=tally["conflict" if k!=u else "agreement"]
            row.update(dict(n=1,paid=int(paid==correct),invert=int(inverted==correct),
                            hidden=int(hidden==correct),changed=int(inverted!=paid),
                            harmed=int(inverted!=paid==correct),saved=int(inverted==correct!=paid),
                            predicted=int(predicted),selected=int(selected)))
            return paid

    rebuilt=w.external(name,{name:Reader})
    if sha256(canonical([[report["key"],*case],rebuilt])).hexdigest()!=digest:
        raise ValueError("Paid replay differs")
    if sum(row["n"] for row in tally.values())!=96:
        raise ValueError("Lost a window")
    for row in tally.values():
        if row["changed"]!=row["harmed"]+row["saved"] or row["paid"]-row["invert"]!=row["harmed"]-row["saved"]:
            raise ValueError("Paired totals")
    return dict(study=study,area=area,index=i,law=law,steps=w.count,**tally)


def run():
    jobs=[(s,(a,i,"test",law,"preview")) for s in ("encoded","passage")
          for a in ("short","long") for i in range(8) for law in ("positive","negative","same")]
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows=list(pool.map(audit,jobs))
    return dict(lives=len(rows),paid=sum(x["steps"] for x in rows),rows=rows)


if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,allow_nan=False))
