"""One-decision explanations of a paid Forecast run. Never a paid policy.

Each version changes a prediction made from the same state, then
disappears. The probes do not receive future observations. "Exact"
uses the grader's law after the paid study. It is not a candidate.
"""
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random
from time import process_time
import json
import os

from transfer.bargain import Bargain
from transfer.forecast import Forecast
from transfer.lagbook import LagBook,Link
from transfer.witness import index,canonical

STORE=Path(__file__).parent/"results"


def truth(w):
    return tuple(Link(1.,value*(1-2*w.offset[f]),lag,w.order.index(f),w.order.index(g),1-2*w.offset[g])
                 for f,g,value,lag in ((0,2,.21,w.delays[0]),(1,3,.25,w.delays[1])))


def terms(model,links):
    a=copy(model)
    a.links=links
    a.prices={}
    a.columns=tuple(sorted({q.column for q in links}|{q.gate for q in links if q.polarity}))
    return a


def projected(a,w,i,bits):
    x,y=w.order.index(2),w.order.index(3)
    def predicted(cmd):
        word=[None]*a.d
        word[x]=(1-2*w.offset[2])*cmd*w.sign*w.stream[i][0][2]
        word[y]=(1-2*w.offset[3])*(2*w.queue[i]-1)
        return tuple(word)
    return LagBook.bid(a,bits)+a.credit**2*a.difference(predicted(1),predicted(-1))/2


def edits(a,w,i,bits):
    for name,b in (("paid",terms(a,a.links)),("prices",terms(a,truth(w)))):
        yield name,b.bid(bits)
        for alias,j in (("omit",11),("sham",6)):
            c=copy(b)
            if b.edges:
                edges=list(b.edges)
                edges[w.order.index(j)]=()
                c.edges=tuple(edges)
            yield name+"_"+alias,c.bid(bits)
        c=copy(b)
        c.ambient=False
        c.prices={}
        yield name+"_mean",c.bid(bits)
        yield name+"_state",projected(b,w,i,bits)


def inspect(w,tapes):
    a=Forecast(13,2,w.v,w.seed)
    rng=Random(w.seed)
    state=w.start
    last=.5
    counts={}
    for i in range(w.count):
        x=w.sensor(i,state,last)
        if i:
            a.learn(x)
        coin=2*rng.random()
        actual=int(tapes[0][i])
        if i in w.events:
            bits=tuple(2*z-1 for z in (*x[:w.v],*x[w.v+1:]))
            s,t,p=w.stream[i][0]
            q=w.queue[i]
            wanted=w.wants(s,p,q)
            kind="agree" if w.sign*p==t else "save" if q else "buy"
            fee=8 if q else (29 if kind=="agree" else 13)
            for name,bid in edits(a,w,i,bits):
                action=int(coin<1+a.command_mean(bid))
                right=2*action-1==wanted
                if name=="paid" and action!=actual:
                    raise ValueError("Sham mismatch")
                if name=="prices_state" and bid*wanted<=0:
                    raise ValueError("Wrong oracle preference")
                row=counts.setdefault(name,{}).setdefault(kind,
                    dict(n=0,answer=0,aim=0,changed=0,loss=0,indifferent=0))
                row["n"]+=1
                row["answer"]+=int(right)
                row["aim"]+=int(bid*wanted>0)
                row["indifferent"]+=int(bid==0)
                row["changed"]+=int(action!=actual)
                row["loss"]+=0 if right else fee
        if a.step(x)!=actual:
            raise ValueError("Changed purchase")
        state=w.advance(i,2*actual-1,state)
        last=int(tapes[1][i])
    a.learn(w.sensor(w.count,state,last))
    return counts


def readout(args):
    namespace,key,a,i,t,law,digest=args
    start=process_time()
    w=Bargain(namespace,a,i,t,law)
    cell=w.external("forecast",{"forecast":Forecast})
    actual=sha256(canonical([[key,a,i,t,law,"forecast"],cell])).hexdigest()
    if actual!=digest:
        raise ValueError("Different paid actions")
    before=process_time()
    rows=inspect(w,cell["tapes"])
    n=len(w.events)
    if sum(row["loss"] for row in rows["paid"].values())/n!=cell["score"]["loss"]:
        raise ValueError("Wrong accounting")
    return dict(area=a,index=i,task=t,law=law,life=actual,edits=rows,
                steps=w.count,stakes=n,extra_cpu=process_time()-before,cpu=process_time()-start)


def run():
    raw=(STORE/"bargain.json").read_bytes()
    records=json.loads((STORE/"bargain-cost.json").read_bytes())
    if not records or any(r["summary_sha256"]!=sha256(raw).hexdigest() for r in records):
        raise ValueError("Wrong source")
    report=json.loads(raw)
    entries=index(report,json.loads((STORE/"bargain-digests.json").read_bytes()))
    p=report["plan"]
    items=[(p["namespace"],report["key"],a,i,t,l,entries[a,i,t,l,"forecast"])
           for a,i,t,l in product(p["areas"],p["calendars"],p["tasks"],p["laws"])]
    if len(items)!=48:
        raise ValueError("Wrong panel")
    with ProcessPoolExecutor(max_workers=6) as workers:
        rows=list(workers.map(readout,items))
    print(json.dumps(dict(mode="escrow",revision=os.environ.get("GA_COMMIT"),
                          bargain=report["evidence"],data=rows),sort_keys=True,allow_nan=False))


if __name__=="__main__":
    run()
