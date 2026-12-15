"""How many first transfers changed because identical columns scored differently?

An audit, not a controller. Rebuild each paid trace and its original probes.
On an *additional* copy before the first unfamiliar relation only, prefer
a constant sign amendment iff the final selected substituted model has
exactly identical signed design columns and the score advantage is at most
1e-9. Do not change earlier model nominations, decisions or future payment.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path

from transfer.coherent import direction
from transfer.invite import CHANGES
from transfer.joint import describe
from transfer.lesson import Lesson,relative
from transfer.panel import panel
from transfer.reassign import Borrow,Search,Transfer,reassign


def signed(data,links):
    """The exact design for each fitted price before centering."""
    import numpy as np
    x,a,y=data
    out=[]
    for q in links:
        if not q.price:
            return None
        sl=slice(len(x)-len(y)-q.lag,len(x)-q.lag)
        u=x[sl]
        together=(u[:,q.partner]==q.sign)
        solo=u[:,q.column]
        altered=u[:,getattr(q,"alternative",q.column)]
        if q.together==-q.price:
            altered=-altered
        elif q.together!=q.price:
            raise ValueError("Not a signed rule")
        out.append(a[sl]*(u[:,q.gate]==q.polarity)*np.where(together,altered,solo))
    return np.stack(out,axis=1)


def collision(data,chosen,width,peer_only):
    import numpy as np
    if not any(isinstance(q,Transfer) for q in chosen):
        return None,None
    top,again=reassign(data,chosen,width,peer_only)
    if again!=chosen:
        raise ValueError("Non-reproducible winner")
    basic,plain=direction(data,chosen)
    margin=float(top-basic)
    left,right=signed(data,again),signed(data,plain)
    same=left is not None and right is not None and np.array_equal(left,right)
    return margin,plain if same and 0<=margin<=1.e-9 else None


class Inspect(Search):
    record=(None,None)

    def fit(self):
        terms=super().fit()
        self.record=(None,None)
        if any(isinstance(q,Transfer) for q in terms):
            self.record=collision(describe(self.rows,self.horizon),terms,self.width,self.peer_only)
        return terms


class Copy:
    def __init__(self,a):
        self.actor=a
        self.history=a.history

    def learn(self,x):
        a=self.actor
        a.learn(x)
        _,new=a.ledger.record
        if new is not None:
            a.links=new
            a.columns=tuple(sorted({q.column for q in new}|{q.gate for q in new}))
            a.cache={}

    def step(self,x):
        return self.actor.step(x)


def replay(job):
    namespace,key,row=job
    a,i,t,law,name=key
    w=Lesson(namespace,a,i,t,law)
    record={}

    class Subject(Borrow):
        bank=Inspect

        def __init__(self,*args):
            super().__init__(*args)
            self.ledger.peer_only=name=="peercheck"

    class Observer:
        def __init__(self,*args):
            self.actor=Subject(*args)
            self.history=self.actor.history

        def __deepcopy__(self,memo):
            return deepcopy(self.actor,memo)

        def learn(self,x):
            a=self.actor
            before=a.steps+1==w.cut
            if before:
                j=w.order.index(2)
                state=(0,0,a.signals(x)[j]*w.signs[j])
                last=x[w.v]
                if w.sensor(state,w.stream[w.cut],last)!=x:
                    raise ValueError("Wrong exposure")
                record["copy"]=w.probe(Copy(a),state,last)
            a.learn(x)
            if before:
                score,plain=a.ledger.record
                record["difference"]=score
                record["identical"]=plain is not None

        def step(self,x):
            return self.actor.step(x)

    if w.external(name,{name:Observer})!=row:
        raise ValueError("Did not replay")
    alt=record.pop("copy")
    raw=row["tapes"][2]
    if not record["identical"] and alt!=raw:
        raise ValueError("Changed a non-tie")
    updates=Counter(cases=1,replaced=int(record["difference"] is not None),
                    tied=int(record["identical"]),changed=int(alt!=raw))
    for j,example in enumerate(CHANGES):
        kind="old" if relative(example)==w.prior else "new"
        updates[kind+"_edits"]+=1
        updates[kind+"_different"]+=int(raw[j]!=alt[j])
        updates[kind+"_raw"]+=int(2*int(raw[j])-1==w.best(example))
        updates[kind+"_copy"]+=int(2*int(alt[j])-1==w.best(example))
    updates["single_diff"]=sum(x!=y for x,y in zip(raw[32:],alt[32:],strict=True))
    return name,updates,record["difference"] if record["identical"] else None


def run():
    folder=Path(os.environ.get("GA_OUTPUT",".run/offline"))/"legacies"
    source=(Path(__file__).parent/"results"/"legacies.json").read_bytes()
    if source!=(folder/"summary.json").read_bytes():
        raise ValueError("Summary drift")
    p,cells=panel(folder)
    jobs=[(p["namespace"],k,r) for k,r in cells.items() if k[-1] in ("peercheck","borrow") and k[-2]=="cross"]
    total={m:Counter() for m in ("peercheck","borrow")}
    ties={m:[] for m in total}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for m,values,margin in pool.map(replay,jobs):
            total[m].update(values)
            if margin is not None:
                ties[m].append(margin)
    return dict(source=sha256(source).hexdigest(),replayed=len(jobs),counts=total,margins=ties)


if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,allow_nan=False))
