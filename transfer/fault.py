"""One deliberately wrong stored transition label; no further learning or payment.

Unlike a sensor intervention in an environment, change only a training
target at a fixed refit, not the next predictor, command, or actual
bill. Reuse the same 128 examples and the same frozen set of prices.
"""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
from itertools import product
from time import process_time
import json
import os

from transfer.circuit import Circuit,Window
from transfer.counted import Counts
from transfer.contact import registration
from transfer.junction import Junction,FRESH
from transfer.study import canonical


class LastFit(Circuit):
    def read(self):
        super().read()
        self.fit=tuple(self.frames)


def edited(frames,row,j):
    data=list(frames)
    old,a,x=data[row]
    data[row]=old,a,(*x[:j],-x[j],*x[j+1:])
    return tuple(data)


def compare(w,learner,state,last):
    marks={}
    reuse={}
    at=w.order.index(9)
    gate=w.order.index(2)
    spare=w.order.index(6)
    active=1-2*w.offset[9]
    for signs in FRESH:
        q=deepcopy(learner)
        view=w.sensor(w.cut,state,last,signs,(1,1))
        bits=tuple(2*b-1 for b in (*view[:w.v],*view[w.v+1:]))
        q.learn(view)
        tape=q.fit
        if len(tape)!=128:
            raise ValueError("Wrong window")
        latest=max(i for i,(x,a,z) in enumerate(tape) if x[at]==active)
        # The final input can coincide with a refit. Do not assume inputs
        # are absent from the corresponding transition-target collection.
        if tape not in reuse:
            trials={}
            for label,history in (("clean",tape),("gate",edited(tape,latest,gate)),("dummy",edited(tape,latest,spare))):
                x=Window(history,1,1)
                y=Counts(history,1,1)
                trials["exact_"+label]=tuple(x.links(j) for j in range(q.d))
                trials["count_"+label]=tuple(y.best(j) for j in range(q.d))
            reuse[tape]=trials
        if q.edges!=reuse[tape]["exact_clean"]:
            raise ValueError("Changed frozen predictor")
        for label,edges in reuse[tape].items():
            r=deepcopy(q)
            r.edges=edges
            bid=r.bid(bits)*w.orientation*signs[2]
            command=r.step(view)
            record=marks.setdefault(label,dict(prefer=0,tie=0,choose=0,moves=""))
            record["prefer"]+=int(bid>0)
            record["tie"]+=int(bid==0)
            record["choose"]+=int(2*command-1==w.orientation*signs[2])
            record["moves"]+=str(command)
    return marks,len(reuse)


class Audit(Junction):
    def check(self,actor,state,bill):
        choices=super().check(actor,state,bill)
        start=process_time()
        self.result,self.fits=compare(self,actor,state,bill)
        self.additional=process_time()-start
        if self.result["exact_clean"]["moves"]!=choices[-8:]:
            raise ValueError("Sham drift")
        return choices


def readout(args):
    namespace,key,a,i,t,digest=args
    start=process_time()
    w=Audit(namespace,a,i,t,"carry")
    cell=w.external("circuit",{"circuit":LastFit})
    actual=sha256(canonical([[key,a,i,t,"carry","circuit"],cell])).hexdigest()
    if actual!=digest:
        raise ValueError("Different base life")
    return dict(area=a,index=i,task=t,sha=actual,fits=w.fits,comparison=w.result,
                extra_cpu=w.additional,steps=w.count,cpu=process_time()-start)


def run():
    report,entries=registration()
    p=report["plan"]
    items=[(p["namespace"],report["key"],a,i,t,entries[a,i,t,"carry","circuit"])
           for a,i,t in product(p["areas"],p["calendars"],p["tasks"])]
    if len(items)!=32:
        raise ValueError("Unregistered scope")
    with ProcessPoolExecutor(max_workers=5) as workers:
        rows=list(workers.map(readout,items))
    print(json.dumps(dict(mode="fault",revision=os.environ.get("GA_COMMIT"),
                          junction=report["evidence"],data=rows),sort_keys=True,allow_nan=False))


if __name__=="__main__":
    run()
