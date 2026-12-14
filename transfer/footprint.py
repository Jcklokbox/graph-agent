"""Isolated Linux memory/time diagnostic; no qualification data.

Run each limit in a fresh process with a hard address-space ceiling.
Report measured hot-path *CPU* and process high-water RSS separately.
A declared memory stop is a veto, never a timing or equality result.
"""
from argparse import ArgumentParser
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
from random import Random
import resource
import subprocess
import sys
from time import monotonic,process_time

from graph_agent.routes import ContextAgent
from transfer.bearer import Bearer,Carrier
from transfer.compact import FoldedBearer,FoldedCarrier
from transfer.vow import LastVow

LIMIT=240
METHODS=dict(context=ContextAgent,lastvow=LastVow,bearer=Bearer,foldbear=FoldedBearer,
             carrier=Carrier,foldcart=FoldedCarrier)
PAIRS=(("bearer","foldbear"),("carrier","foldcart"))


def digest(x):
    return sha256(json.dumps(x,sort_keys=True,allow_nan=False,separators=(",",":")).encode()).hexdigest()


def input_set(count,vary):
    # Same order and pre-accounted meter draws regardless of the policy or action.
    words=Random(887).sample(range(256),count)
    sequence=[tuple((x>>i)&1 for i in range(8)) for x in words]
    coins=Random(916)
    return [(sequence[i%count],coins.randrange(2) if vary else .5)
            for i in range(max(256,count*4)+1)]


def count_pages(actor):
    graph=getattr(actor,"guide",None)
    if graph is None:
        return None
    entries=[q for page in graph.pages.values() for q in page.ledger.values()]
    accounts=set(entries)
    groups=sum(len(h.trial.groups) if hasattr(h.trial,"groups") else len(h.trial.rows) for h in accounts)
    return dict(pages=len(graph.pages),bills=len(entries),specialized=len(accounts),
                comparisons=sum(len(h.trial.rows) for h in entries),computed=groups)


def exercise(name,count,kind):
    samples=input_set(count,kind=="vary")
    before=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    class_ = METHODS[name]
    t=process_time()
    actor=class_(9,3,8,77)
    moves=[]
    trace=[]
    for i in range(len(samples)-1):
        x,b=samples[i]
        a=actor.step((*x,b))
        y,c=samples[i+1]
        if type(a) is not int or not 0<=a<3:
            raise ValueError("Bad command")
        actor.learn((*y,c))
        moves.append(a)
        if hasattr(actor,"resolution"):
            trace.append(actor.resolution)
    cpu=process_time()-t
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(status="done",steps=len(moves),cpu=cpu,initial_kib=before,peak_kib=peak,
                state=count_pages(actor),moves=digest(moves),trace=digest([asdict(r) for r in trace]))


def child(name,n,kind):
    cap=LIMIT*2**20
    resource.setrlimit(resource.RLIMIT_AS,(cap,cap))
    try:
        r=exercise(name,n,kind)
    except MemoryError:
        # Leave the traceback (which retains all of the actor's state)
        # behind before allocating a cost record.
        r=None
    if r is None:
        r=dict(status="out-of-space",peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    print(json.dumps(r,sort_keys=True))


def trial(name,n,kind):
    cli=[sys.executable,"-B","-S","-m","transfer.footprint","--one",name,str(n),kind]
    p=subprocess.run(cli,capture_output=True,text=True,check=True,timeout=90)
    r=json.loads(p.stdout)
    print(n,kind,name,r["status"],round(r["peak_kib"]/1024,1),flush=True)
    return r


def leases():
    """Open Market exposures only. Compare to their earlier exact paid records."""
    from transfer.market import Market
    from transfer.panel import panel
    p,rows=panel(Path(os.environ["GA_OUTPUT"])/"market")
    steps={}
    for before,after in PAIRS:
        spent=process_time()
        actions=cases=0
        for (a,i,t,l,m),item in rows.items():
            if m!=before or i!=p["areas"].index(a):
                continue
            world=Market(p["namespace"],a,i,t,l)
            new=world.external(after,METHODS)
            if new!=item:
                raise ValueError("Market history mismatch")
            cases+=1
            actions+=item["score"]["turns"]
        if cases!=8:
            raise ValueError("Expected eight open lives")
        steps[after]=dict(cases=cases,actions=actions,cpu=process_time()-spent)
        print("repeated",before,steps[after],flush=True)
    return steps


def run():
    zero=monotonic()
    runs=[]
    matched=0
    for n in (4,12,24,48,65,128,256):
        for kind in ("flat","vary"):
            data={m:trial(m,n,kind) for m in METHODS}
            for m,q in PAIRS:
                if data[m]["status"]=="done":
                    if any(data[m][k]!=data[q].get(k) for k in ("steps","moves","trace")):
                        raise ValueError("Factoring changed a decision")
                    matched+=data[m]["steps"]
            runs.append(dict(words=n,prices=kind,results=data))
    market=leases()
    print(json.dumps(dict(mode="turnover",market=market,revision=os.environ.get("GA_COMMIT","local"),
                          python=platform.python_version(),platform=sys.platform,
                          limit_mib=LIMIT,checked_steps=matched,elapsed_s=monotonic()-zero,
                          conditions=runs),allow_nan=False,sort_keys=True))


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--one",nargs=3)
    opt=cli.parse_args()
    if opt.one:
        method,count,law=opt.one
        child(method,int(count),law)
    else:
        if not sys.platform.startswith("linux"):
            raise ValueError("Linux ru_maxrss units required")
        run()
