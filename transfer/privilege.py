"""A reader knows the wiring, possible laws, prices and onset, not which law holds.

Compare the information in the actual paid tapes to the learner's
choices on them. A readout only. We condition on observed commands:
for the same visible history their probabilities are identical in all
hypotheses. One reader prices both lagged contributions, a deliberately
crude second ignores all money except the joint 24-point service.
Neither changes a single choice and neither is an admissible agent.
"""
from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import fmean

from transfer.panel import panel
from transfer.switchboard import Switchboard,PLAN,source

LAWS=PLAN["laws"]


def update(weights,prices,bill):
    # Exact integer likelihoods up to a common power of 100.
    if not all(0<=p<=100 for p in prices):
        raise ValueError("Invalid conditional price")
    out=[w*(p if bill else 100-p) for w,p in zip(weights,prices,strict=True)]
    if not any(out):
        raise ValueError("Impossible payment")
    return out


def correctness(weights,directions,actual):
    vote=sum(w*x for w,x in zip(weights,directions,strict=True))
    return .5 if not vote else int(vote*actual>0)


def measure(w,tapes):
    actions,bills=map(lambda s:tuple(map(int,s)),tapes[:2])
    if len(actions)!=w.count or len(bills)!=w.count:
        raise ValueError("Wrong length")
    true=LAWS.index(w.law)
    issued=[[50]*len(LAWS) for _ in range(w.count)]
    separate={}
    beliefs={"full":[1]*len(LAWS),"alone":[1]*len(LAWS)}
    rows=defaultdict(list)
    checkpoints={}
    seen=n=0
    g=h=0
    s=v=c=1
    for j,((r,b,p,k,z,t,d),cmd,y) in enumerate(zip(w.stream[:-1],actions,bills,strict=True)):
        u,switch=w.extra[j],w.cues[j]
        a=2*cmd-1
        if j in w.trades and w.opening<=j<w.back:
            if n in (0,64,128,223):
                checkpoints[f"seen_{n}"]=seen
                for reader,weights in beliefs.items():
                    checkpoints[f"{reader}_confidence_{n}"]=100*weights[true]/sum(weights)
                    checkpoints[f"{reader}_sure_{n}"]=100*int(20*weights[true]>=19*sum(weights))
            if k!=u:
                directions=[p*(z if d else t)*source(l,k,u,switch) for l in LAWS]
                section="early" if n<64 else "warm" if n<128 else "late"
                rows["actual_"+section].append(int(a==directions[true]))
                for reader,weights in beliefs.items():
                    rows[reader+"_"+section].append(correctness(weights,directions,directions[true]))
            n+=1
        # Every choice above precedes the current bill.
        first=j+w.delays[0]
        if g and first<w.count:
            joint=h and w.opening<=j-1<w.back
            effects=[24*a*(source(l,s,v,c) if joint else s) for l in LAWS]
            for i,f in enumerate(effects):
                issued[first][i]+=f
            if len(set(effects))>1:
                if first in separate:
                    raise ValueError("Two first invoices")
                separate[first]=[50+z for z in effects]
        second=j+w.delays[1]
        if h and second<w.count:
            for i in range(len(LAWS)):
                issued[second][i]+=26*a*t
        if y!=int(w.rolls[j]<issued[j][true]):
            raise ValueError("Factual cost did not match")
        if j in separate:
            seen+=1
            beliefs["full"]=update(beliefs["full"],issued[j],y)
            beliefs["alone"]=update(beliefs["alone"],separate[j],y)
        elif len(set(issued[j]))!=1:
            raise ValueError("Unregistered evidence")
        g,h,s,v,c=int(r and a==p),b,k,u,switch
    if n!=224 or len(rows)!=9:
        raise ValueError("Missing conflict section")
    return {k:100*fmean(v) for k,v in rows.items()}|checkpoints


def run():
    path=Path(os.environ.get("GA_OUTPUT",".run/offline"))/"switchboard"
    raw=(Path(__file__).parent/"results"/"switchboard.json").read_bytes()
    if raw!=(path/"summary.json").read_bytes():
        raise ValueError("Source mismatch")
    plan,cells=panel(path)
    groups=defaultdict(list)
    for (a,i,t,l,m),row in cells.items():
        w=Switchboard(plan["namespace"],a,i,t,l)
        audit=measure(w,row["tapes"])
        if abs(audit["actual_late"]-row["score"]["conflict"])>1.e-9:
            raise ValueError("Late conflict did not match")
        groups[m+"_"+l].append(audit)
    def average(rows):
        return {k:fmean(r[k] for r in rows) for k in rows[0]}
    return dict(source=sha256(raw).hexdigest(),tapes=len(cells),payments=len(cells)*Switchboard.count,
                observed={k:average(v) for k,v in groups.items()})


if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,allow_nan=False))
