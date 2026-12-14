"""Reprice the second contact if the first misfire was a one-off.

Use actual paid Trick commands through that second choice only. The
alternative pays exactly the same bills and presents the same sensory
inputs through that choice: the law of the next transition, not any
past input, changes. No claims about a later counterfactual trajectory.
"""
from argparse import ArgumentParser
from pathlib import Path
import json

from transfer.bargain import Bargain
from transfer.panel import panel
from transfer.payback import loss
from transfer.study import estimate


def alternate(plan,records):
    views={}
    for k,row in records.items():
        a,i,t,l,m=k
        if l!="trick":
            continue
        w=Bargain(plan["namespace"],a,i,t,l)
        v=Bargain(plan["namespace"],a,i,t,"carry")
        if any(getattr(w,p)!=getattr(v,p) for p in ("queue","rolls","stream","order","start","events")):
            raise ValueError("Unmatched worlds")
        j=sorted(w.events)[1]
        y,z=w.start,v.start
        bills=[0]*w.count
        last=.5
        da,db=w.delays
        for now in range(j+1):
            if (y!=z or w.sensor(now,y,last)!=v.sensor(now,z,last)):
                raise ValueError("Different prefix")
            cmd=2*int(row["tapes"][0][now])-1
            if now==j:
                break
            s,u,_=w.stream[now][0]
            bills[now+da]+=21*cmd*s*y[0]
            bills[now+db]+=25*cmd*u*y[4]
            last=int(w.rolls[now]<50+bills[now])
            if last!=int(row["tapes"][1][now]):
                raise ValueError("Changed bill")
            y=w.advance(now,cmd,y)
            # Variant shares the exception at first contact, then returns
            # to normal (no further joint contact before j).
            z=(w if now==w.cut else v).advance(now,cmd,z)
        if w.advance(j,cmd,y)[1]==v.advance(j,cmd,z)[1]:
            raise ValueError("Missing distinguishing observation")
        views.setdefault(m,{})[a,i,t]=dict(permanent=loss(w,j,cmd),temporary=loss(v,j,cmd),
                                          compete=w.queue[j],through=j+1)
    result={}
    for m,cases in views.items():
        result[m]=dict(cases=len(cases),through=sum(x["through"] for x in cases.values()),
                       competition=sum(x["compete"] for x in cases.values()))
        for kind in ("permanent","temporary"):
            result[m][kind]=estimate({k:v[kind] for k,v in cases.items()},plan)
    return result


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("directory",type=Path)
    print(json.dumps(alternate(*panel(cli.parse_args().directory)),sort_keys=True))
