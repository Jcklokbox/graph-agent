"""Charge the actions at the start of each long market, not the bills received then.

A few bills from these actions arrive later. Before the first joint
event neither service's availability can be changed by a command.
The archive stores exactly the commands and corresponding bills. This
program checks the pricing arithmetic and the recoded counterfactual
gate path, without running another learner.
"""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from transfer.tour import Tour,PLAN as TOUR_PLAN


WINDOWS=((0,64),(64,128),(128,256),(256,512),(512,1024),(1024,1536),
         (0,256),(0,512),(0,1024))


def first(w,commands,bills,n):
    if n>w.cut or len(commands)<n or len(bills)<n:
        raise ValueError("Restrict attribution to the initial separated interval")
    income=[50]*n
    state=other=w.start
    result=[]
    for j in range(n):
        a=2*int(commands[j])-1
        g,h=state[0],state[4]
        if (g,h)!=(other[0],other[4]) or j in w.events:
            raise ValueError("Action-dependent availability")
        x,y=w.prices(j)
        u=x*w.stream[j][0][0]*g
        v=y*w.targets[j]*h
        for amount,delay in zip((u,v),w.delays,strict=True):
            if j+delay<n:
                income[j+delay]+=amount*a
        if int(w.rolls[j]<income[j])!=int(bills[j]):
            raise ValueError("Unexpected paid bill")
        state=w.advance(j,a,state)
        other=w.advance(j,-a,other)
        paid=50+a*(u+v)
        result.append((paid,g,h,(u+v)*a>0,abs(u+v)-a*(u+v)))
    return result


def subtotal(interval):
    payments,g,h,correct,gap=zip(*interval,strict=True)
    one=[ok for x,y,ok in zip(g,h,correct,strict=True) if x!=y]
    if not one:
        raise ValueError("No single service")
    return fmean(payments),100*fmean(one),fmean(gap)


def audit(path):
    from transfer.panel import panel
    p,rows=panel(path)
    if p["domain"]!="tour":
        raise ValueError("Not a stream of market and short tasks")
    all_=defaultdict(list)
    for (a,i,t,l,m),r in rows.items():
        w=Tour(p["namespace"],a,i,t,l)
        for leg in ("out","home"):
            data=first(getattr(w,leg),*r["tapes"][leg][:2],1536)
            for start,end in WINDOWS:
                all_[m,leg,start,end].append(subtotal(data[start:end]))
    for m in p["methods"]:
        for leg in ("out","home"):
            print(m,leg,[" / ".join("%.2f"%fmean(q) for q in zip(*all_[m,leg,j,k],strict=True)) for j,k in WINDOWS])


# Score the original Tour legs a second way. No change of actions,
# observations, exploration coins or actual payment clock.



INTERVALS=(("first",0,128),("head",0,256),("early",0,512),("all",0,1024),("later",512,1024))
MEASURES=("price","single","lost")
NAMES=tuple(leg+"_"+label+"_"+kind for leg in ("out","home")
            for label,_,_ in INTERVALS for kind in MEASURES)
PLAN=dict(TOUR_PLAN,fields=(*TOUR_PLAN["fields"],*NAMES),domain="arrival")


class Arrival(Tour):
    def external(self,name,roster,saved=None):
        r=super().external(name,roster,saved)
        for leg in ("out","home"):
            first_k=first(getattr(self,leg),*r["tapes"][leg][:2],1024)
            for label,i,j in INTERVALS:
                for kind,z in zip(MEASURES,subtotal(first_k[i:j]),strict=True):
                    r["score"][leg+"_"+label+"_"+kind]=z
        return r


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("tour",type=Path)
    args=cli.parse_args()
    print(WINDOWS,"Expected per 100 / correct sole offers % / lost per 100")
    audit(args.tour)
