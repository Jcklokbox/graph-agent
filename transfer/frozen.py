"""Intervene on a reused sign without changing credit or admissibility.

Replay each paid Reserve prefix from Recall. Lock only the list of
nominated questions. Compare normal revaluation with keeping the old
sign of a price at its *current* absolute magnitude. A separate readout
also alters just the current action on the normal locked history, with
the original uniform coin; it cannot change future experience.
"""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import replace
from math import copysign
from pathlib import Path
from statistics import fmean,stdev
import json
import os

from transfer.freight import advantage
from transfer.panel import panel
from transfer.recall import fork,SPAN
from transfer.reserve import Reserve,signature
from transfer.shadow import LogBank,LogCoin,stream
from transfer.tour import Tour,Relay


class Audit(Reserve):
    book_type=LogBank
    preserve=False
    trace=None

    def anchored(self,terms):
        return tuple(replace(q,price=copysign(q.price,self.saved[signature(q)].last.price))
                     for q in terms)

    def price(self):
        values=super().price()
        return self.anchored(values) if self.preserve else values

    def step(self,x):
        actual=super().step(x)
        if self.trace is None:
            return actual
        d=self.last_decision
        address=self.pending[2]
        regular=self.book.normal.active
        def choice(terms):
            delay=0. if regular else (sum(q.quote(address) for q in self.links if q.lag)
                                       +sum(q.quote(address) for q in terms))
            mean=advantage(d.current+delay+d.access,.96 if self.quote.active else self.bonus)
            return int(2*self.rng.last<1+mean)
        if choice(self.loans)!=actual:
            raise ValueError("Cannot recover the actual choice")
        active={} if regular else {signature(q):q for q in self.loans if q.quote(address)}
        self.trace.append((actual,choice(self.anchored(self.loans)),choice(()),bool(self.links),active))
        return actual


def reference(w,side):
    """For auditing only, never passed to the policy."""
    d=len(w.order)
    col=w.order.index(side)
    if side:
        col+=d*(2+2*w.order.index(6)+int(not w.offset[6]))
    k=(w.delays[side],col,w.order.index(side+2),1-2*w.offset[side+2])
    return k,1-2*w.offset[side]


def restore(w,tapes,cls=Audit):
    v=w.out.v
    replay=Relay(cls,v,w.out.seed)
    replay.begin(v)
    replay.actor.rng=LogCoin(w.out.seed)
    for tag,bits,a,b,_,_ in stream(w,tapes):
        if replay.step((*bits[:v],.5,*bits[v:]))!=a:
            raise ValueError(f"Prefix mismatch at {tag}.{replay.steps}")
        replay.learn((*bits[:v],b,*bits[v:]))
    if replay.steps!=5248 or replay.bills!=5247:
        raise ValueError("Wrong moment of intervention")
    return replay


def inspect(args):
    namespace,case,r=args
    area,i,task,law,_=case
    w=Tour(namespace,area,i,task,law)
    root=restore(w,r["tapes"])
    saved={k:t.last for k,t in root.actor.saved.items()}
    if any(not v.price for v in saved.values()):
        raise ValueError("Unspecified old sign")
    outputs=[]
    for side,kind in enumerate(("visible","memory")):
        sample={}
        for mode in ("original","locked","old"):
            relay=deepcopy(root)
            actor=relay.actor
            actor.locked=mode!="original"
            actor.preserve=mode=="old"
            actor.trace=[] if mode=="locked" else None
            paid,rows=fork(w.home,kind,actor=relay)
            if mode=="original" and paid!=r["tapes"]["home"][3][kind]:
                raise ValueError("Unmodified branch mismatch")
            if actor.locked and {k:t.last for k,t in actor.saved.items()}!=saved:
                raise ValueError("Changed inventory")
            if actor.trace:
                history=actor.trace
            sample[mode]=rows
        key,sign=reference(w.home,side)
        if len(history)!=SPAN+max(w.home.delays):
            raise ValueError("Missing readout")
        cost={m:fmean(x[0] for x in rows) for m,rows in sample.items()}
        observations=defaultdict(list)
        for j,((a,b,c,links,active),(cash,g,h,correct)) in enumerate(zip(history[:SPAN],sample["locked"],strict=True)):
            if not all((r[j][1],r[j][2])==(g,h) for r in sample.values()):
                raise ValueError("Physical opportunity changed")
            if g==h:
                continue
            changed=h==side
            exact=changed and key in active
            switched=exact and active[key].price*sign<0 and saved[key].price*sign>0
            row=dict(accurate=correct,original=sample["original"][j][3],old=sample["old"][j][3],
                     keep_now=correct==(a==b),off_now=correct==(a==c),
                     fix=correct and a!=b,harm=not correct and a!=b,
                     isolated=not links,isolated_net=(2*correct-1)*(a!=b and not links),
                     direct=switched,direct_net=(2*correct-1)*(a!=b and switched and len(active)==1))
            label="changed" if changed else "held"
            observations[label].append(row)
            if j<128 or j>=256:
                observations[label+("_first" if j<128 else "_late")].append(row)
        for key2,items in observations.items():
            cost.update({key2+"_"+k:100*fmean(x[k] for x in items) for k in items[0]})
        cost.update(present=100*(key in saved),faithful=100*(key in saved and saved[key].price*sign>0))
        cost["gain"]=cost["locked"]-cost["old"]
        outputs.append((law,kind,(area,i),cost))
    return outputs


def pool(rows):
    # Equal weight to the paired calendar (two price spreads).
    by=defaultdict(list)
    for group,income in rows:
        by[group].append(income)
    if len(by)!=8 or any(len(group)!=2 for group in by.values()):
        raise ValueError("Missing pair")
    stats={}
    for k in rows[0][1]:
        values=[fmean(x[k] for x in pair) for pair in by.values()]
        avg=fmean(values)
        half=2.365*stdev(values)/len(values)**.5
        stats[k]=[round(t,4) for t in (avg,avg-half,avg+half)]
    return stats


def audit(path,workers=6):
    p,rows=panel(path)
    if p["domain"]!="recall" or "reserve" not in p["methods"]:
        raise ValueError("Use Recall")
    args=[(p["namespace"],case,r) for case,r in rows.items() if case[-1]=="reserve"]
    if len(args)!=32:
        raise ValueError("Need 32 prefixes")
    parts=defaultdict(list)
    with ProcessPoolExecutor(workers) as executor:
        for answer in executor.map(inspect,args):
            for law,kind,group,result in answer:
                parts[law+"_"+kind].append((group,result))
    return dict(prefix=5248*32,original=523*64,conditional=523*128,
                results={k:pool(v) for k,v in parts.items()})


if __name__=="__main__":
    cmd=ArgumentParser(description=__doc__)
    cmd.add_argument("--path",type=Path,default=Path(os.getenv("GA_OUTPUT","."))/"recall")
    print(json.dumps(audit(cmd.parse_args().path),sort_keys=True))
