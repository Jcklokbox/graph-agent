"""Check NearMap through an evaluator-free, public, single-call interface.

python -B -m transfer.highlight --example # first unselected pair
python -B -m transfer.highlight           # also replay the registered slice
"""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path

from transfer.coupled import replay

from transfer.exhibit import entry
from transfer.frontier import Frontier
from transfer.renovate import PLAN,Renovate
from transfer.switchboard import CASES,source
from transfer.witness import canonical


FIRST=(("short",0,"passive","positive_stay","nearmap"),
       ("short",0,"passive","positive_turn","nearmap"))
FIXED=(1,-1,1,-1,1)


def one(args):
    case,fast,folder=args
    receipt,digest=entry("renovate",case)
    notes={}
    created=[]
    example=case in FIRST and not fast

    frames=[]
    other=[]
    def encode(x):
        row="".join("." if v==.5 else str(int(v)) for v in x)
        if tuple(.5 if c=="." else int(c) for c in row)!=tuple(x):
            raise ValueError("Not binary")
        return row

    class Observer(Renovate):
        def report(self,n,kind,actor,action,door,k,u,c):
            _,_,_,_,z,t,mark=self.stream[n]
            right=door*(z if mark else t)*source(self.price(n),k,u,self.motion(n,c,door))
            row=actor.decision()
            if (row["tick"]!=n+1 or row["action"]!=action or row["payment_sensor"]!=self.v
                    or row["chance_of_one"] not in (.125,.5,.875) or row!=actor.decision()):
                raise ValueError("Decision metadata")
            notes[kind]=dict(bidder=row,evaluator=dict(best=int(right>0),door=int(door>0)))

        def intervention(self,actor,state,row,last):
            ordinary=super().intervention(actor,state,row,last)
            n=actor.live.steps+int(actor.live.pending is not None)
            if n==self.tickets[384]:
                _,_,_,_,z,t,mark=row
                b,p,k,u,c=FIXED
                test=self.display(state,(1,b,p,k,z,t,mark),u,c,last)
                if example:
                    other.append(encode(test))
                clone=deepcopy(actor.live)
                a=clone(test)
                if int(ordinary[CASES.index(FIXED)])!=a:
                    raise ValueError("Single-call edit differs")
                self.report(n,"fixed",clone,a,p,k,u,c)
            return ordinary

    w=Observer(receipt["plan"]["namespace"],*case[:-1])

    class Adapter:
        def __init__(self,*args):
            self.live=Frontier(*args,batched=fast)
            self.bill=None
            self.tick=0
            created.append(self)

        def __deepcopy__(self,memo):
            if self.bill is not None:
                raise ValueError("Wrong intervention order")
            return deepcopy(self.live,memo)

        def step(self,x):
            n=self.tick
            if n and self.bill!=x:
                raise ValueError("Missing or changed frame")
            self.tick+=1
            self.bill=None
            if example:
                frames.append(encode(x))
            a=self.live(x)
            if n==w.tickets[384]:
                _,_,d,k,*_=w.stream[n]
                w.report(n,"paid",self.live,a,d,k,w.extra[n],w.cues[n])
            return a

        def learn(self,y):
            if self.bill is not None:
                raise ValueError("Repeated payment")
            self.bill=y

    data=w.external("nearmap",{"nearmap":Adapter})
    reader,=created
    reader.live.learn(reader.bill)
    if (reader.tick!=w.count or reader.live.steps!=w.count or reader.live.pending is not None
            or set(notes)!={"fixed","paid"}
            or sha256(canonical([[receipt["key"],*case],data])).hexdigest()!=digest):
        raise ValueError("Did not reproduce the original price or decisions")
    result=dict(case=case,batched=fast,receipt=digest,steps=w.count)
    if example:
        result.update(notes=notes,gap=w.tickets[384]-w.change)
    if example and folder is not None:
        frames.append(encode(reader.bill))
        raw="".join(x+"\n" for x in frames).encode("ascii")
        altered,=other
        label=case[3]
        spec=dict(count=w.count,tick=w.tickets[384]+1,case=case,value_index=w.v,width=14,seed=w.seed,
                  frames=sha256(raw).hexdigest(),other=altered,cell_digest=digest,
                  actions=sha256(data["tapes"][0].encode("ascii")).hexdigest())
        with (folder/(label+".json")).open("xb") as f:
            f.write(canonical(spec))
        with (folder/(label+".txt")).open("xb") as f:
            f.write(raw)
        expected={k:n["bidder"] for k,n in notes.items()}
        if replay(folder,label)!=expected or replay(folder,label,True)!=expected:
            raise ValueError("Standalone history differs")
        result.update(frame_digest=spec["frames"],action_digest=spec["actions"])
    return result


def main():
    p=ArgumentParser()
    p.add_argument("--example",action="store_true")
    p.add_argument("--write",type=Path)
    args=p.parse_args()
    root=args.write
    if root is None and not args.example and os.environ.get("GA_OUTPUT"):
        root=Path(os.environ["GA_OUTPUT"])/"renewal-lab"
    if root is not None:
        root.mkdir()
    if not args.example:
        cases=product(PLAN["areas"],range(2),PLAN["tasks"],PLAN["laws"],("nearmap",))
        queue=[(case,False,root) for case in cases]+[(case,True,None) for case in FIRST]
        with ProcessPoolExecutor(max_workers=6) as pool:
            records=list(pool.map(one,queue))
    else:
        records=[one((case,False,root)) for case in FIRST]
    if len(records)!=(50 if not args.example else 2):
        raise ValueError("Missing replay")
    print(json.dumps(dict(count=len(records),standalone=4 if root is not None else 0,steps=sum(r["steps"] for r in records),records=records),
                     sort_keys=True,allow_nan=False,default=lambda x:x.item()))


if __name__=="__main__":
    main()
