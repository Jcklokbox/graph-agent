"""Diagnose short-task errors on unchanged paid prefixes, not new life outcomes.

Reconstruct the display from each recorded action, reveal the bill at
the next step and check every factual Freight move before accepting
the estimates. Competing decisions use the same uniform coin. A fresh
bank is an informed diagnostic; a label is never passed to the tested
actor. No alternate action, imagined reward or reset of that actor.
"""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random
from statistics import fmean
import json
import os

from field_panel import worlds
from transfer.freight import Freight,advantage
from transfer.panel import panel
from transfer.postmark import Postmark
from transfer.rekey import SerialBook
from transfer.screened import Screen
from transfer.tour import Tour


def short(slot,key,commands):
    if key=="stamp":
        w=Postmark("first","set",(slot+4)%12,"rain","stamp")
        for j in range(worlds.HORIZON):
            yield w.frames[j],w.responses.get(j),j>=80
        return
    i=(slot+4)%12 if key=="passive" else slot
    name="resource" if key=="passive" else key
    display=Screen(None,f"field:display:one:first:{i}:{name}","rain")
    w=worlds.Tape("first",i,name)
    s=w.stream("null" if key=="passive" else "live")
    cur=next(s)
    for j,a in enumerate(commands):
        display.time=j
        yield display.read((*cur.frame,.5))[:-1],cur.preferred,j>=w.cut
        if j+1<len(commands):
            cur=s.send(int(a))


def stream(w,tapes):
    v=w.out.v
    for key in ("out",*w.order):
        moves,bills=tapes[key][:2]
        if key=="out":
            state=w.out.start
            for j,(a,r) in enumerate(zip(moves,bills,strict=True)):
                x=w.out.sensor(j,state,.5)
                yield key,(*x[:v],*x[v+1:]),int(a),int(r),None,False
                state=w.out.advance(j,2*int(a)-1,state)
        else:
            for a,r,(frame,goal,test) in zip(moves,bills,short(w.slot,key,moves),strict=True):
                yield key,frame,int(a),int(r),goal,test


class LogCoin(Random):
    def random(self):
        self.last=super().random()
        return self.last


class LogBank(SerialBook):
    def quote(self,word):
        self.normal=super().quote(word)
        return self.normal


class Readout(Freight):
    book_type=LogBank


def against(q):
    return advantage(q.diff,.96) if q.active else 0.


def inspect(args):
    namespace,case,r=args
    w=Tour(namespace,*case[:-1])
    v=w.out.v
    actor=Readout(13,2,v,w.out.seed)
    actor.rng=LogCoin(w.out.seed)
    last=.5
    old=None
    lines=[]
    for k,(key,bits,a,b,target,test) in enumerate(stream(w,r["tapes"])):
        x=(*bits[:v],last,*bits[v:])
        if k:
            actor.learn(x)
        observed=actor.step(x)
        if observed!=a:
            raise ValueError(f"Wrong factual price {case} {k}")
        last=b
        if key=="out":
            continue
        if key!=old:
            fresh=SerialBook(len(bits),2)
            old=key
        trial=fresh.quote(actor.signals(x))
        fresh.pay(a,b)
        if target is None:
            continue
        d=actor.last_decision
        normal=actor.book.normal
        def hit(mean):
            return int(2*actor.rng.last<1+mean)==target
        metrics=dict(actual=hit(d.mean),fast=hit(actor.fast_mean),regular=hit(against(normal)),
                     fresh=hit(against(trial)),slow=hit(actor.slow_mean),letter=d.basis=="letter",
                     delayed=bool(d.delayed),access=bool(d.access),fired=actor.quote.active,
                     fast_fixes=actor.fast_mean!=d.mean and hit(actor.fast_mean) and not hit(d.mean),
                     fast_harms=actor.fast_mean!=d.mean and hit(d.mean) and not hit(actor.fast_mean),
                     recoded=actor.book.subset is not None,cold_coded=fresh.subset is not None,
                     same=actor.book.subset==fresh.subset)
        lines.append((key,w.order.index(key),test,metrics))
    if actor.steps!=4096+len(w.order)*128-1:
        raise ValueError("Incomplete prefix")
    for key in w.order:
        value=fmean(o["actual"] for tag,_,at,o in lines if at and tag==key)
        if abs(100*value-r["score"][key])>1e-6:
            raise ValueError("Target identification failed")
    return lines


def audit(path,workers=6):
    p,rows=panel(path)
    if p["domain"]!="tour" or "freight" not in p["methods"]:
        raise ValueError("Use the original paid history")
    args=[(p["namespace"],case,r) for case,r in rows.items() if case[-1]=="freight"]
    groups=defaultdict(list)
    with ProcessPoolExecutor(workers) as pool:
        for data in pool.map(inspect,args):
            own=defaultdict(list)
            for key,j,test,row in data:
                if test:
                    own[key].append(row)
                    own["leg"+str(j)].append(row)
                    own["pooled"].append(row)
                else:
                    own["before"].append(row)
            for key,group in own.items():
                groups[key].append({k:fmean(r[k] for r in group) for k in group[0]})
    return dict(prefix=len(args)*(4096+128*9),cases=len(args),
                rates={key:{k:round(100*fmean(r[k] for r in group),4) for k in group[0]}
                       for key,group in sorted(groups.items())})


if __name__=="__main__":
    cmd=ArgumentParser(description=__doc__)
    cmd.add_argument("--path",type=Path,default=Path(os.getenv("GA_OUTPUT","."))/"tour")
    print(json.dumps(audit(cmd.parse_args().path),sort_keys=True))
