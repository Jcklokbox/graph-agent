"""Check which split price reached the paid forecast, without intervening."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path

from transfer.invite import Invite,optimum
from transfer.joint import Joint
from transfer.panel import panel


def roles(w):
    g,h,s,_,_,_,_,z,d=map(w.order.index,range(9))
    mem=(2+2*d+int(w.signs[d]>0))*9+z
    return ((w.delays[0],s,g,w.signs[g]),(w.delays[1],mem,h,w.signs[h]))


def match(qs,r):
    return tuple(any((q.lag,q.column,q.gate,q.polarity)==v for q in qs) for v in r)


def replay(entry):
    namespace,key,row=entry
    a,i,t,law,name=key
    w=Invite(namespace,a,i,t,law)
    true=roles(w)
    result=Counter()

    class Observer:
        def __init__(self,*args):
            self.actor=Joint(*args)

        def __deepcopy__(self,memo):
            return deepcopy(self.actor,memo)

        def learn(self,x):
            self.actor.learn(x)

        def step(self,x):
            subject=self.actor
            j=subject.steps
            answer=subject.step(x)
            if j<w.tickets[-64] or j not in w.trades:
                return answer
            links=subject.links
            one,two=match(links,true)
            kind="absent"
            if one and two:
                g=next(q for q in links if q.lag==true[0][0])
                h=next(q for q in links if q.lag==true[1][0])
                change=lambda q:q.together*q.price<0
                split=any(q.together!=q.price for q in links)
                kind="flipped" if change(g) and not change(h) else "partial" if split else "pooled"
            right=optimum(w.stream[j][2:],law)
            result.update(dict(n=1,one=int(one),two=int(two),paid=int(2*answer-1==right)))
            result[kind]+=1
            result[kind+"_hit"]+=int(2*answer-1==right)
            return answer

    rebuilt=w.external(name,{name:Observer})
    if rebuilt!=row or result["n"]!=64:
        raise ValueError("Not a matching paid life")
    return a,i,law,result


def run():
    path=Path(os.environ.get("GA_OUTPUT",".run/offline"))/"jointprice"
    source=(Path(__file__).parent/"results"/"jointprice.json").read_bytes()
    if source!=(path/"summary.json").read_bytes():
        raise ValueError("Summary drift")
    p,cells=panel(path)
    jobs=[(p["namespace"],k,r) for k,r in cells.items() if k[-1]=="jointprice"]
    total={l:Counter() for l in p["laws"]}
    calendars=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for a,i,l,values in pool.map(replay,jobs):
            total[l].update(values)
            calendars.append([a,i,l,dict(values)])
    return dict(source=sha256(source).hexdigest(),replayed=len(jobs),counts=total,calendars=calendars)


if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True))
