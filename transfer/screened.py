"""Keep all Field Panel tasks, actions, prices and horizons unchanged.

Transform a reading at the *boundary*, not the world. Add nine anonymous
ports: none, one or all use independent fair coins instead of constants.
The same code and coin tapes serve every branch and every learner. A
method receives only the transformed reading and its ordinary seed.
"""
from hashlib import sha256
from random import Random
import gzip
import json

from field_panel import metrics, worlds
from field_panel.controls import TwoStep
from field_panel.report import inspect
from transfer.yard import Yard


ACTIVE={"still":0,"blink":1,"rain":9}


class Screen:
    def __init__(self,actor,label,mode):
        self.actor=actor
        def draw(tag):
            return Random(sha256(f"{label}:{tag}".encode()).digest())
        codes=draw("order")
        self.order=codes.sample(range(12),12)
        self.mask=tuple(codes.randrange(2) for _ in range(12))
        noise=draw("extra")
        self.frames=[tuple(noise.randrange(2) for j in range(9)) for i in range(worlds.HORIZON+1)]
        self.active=ACTIVE[mode]
        self.time=0
        self.arrival=None
        self.pending=False

    def read(self,x):
        first=self.frames[self.time][:self.active]
        bits=(*x[:3],*first,*([0]*(9-self.active)))
        return (*(bits[j]^self.mask[j] for j in self.order),x[3])

    def step(self,x):
        z=self.read(x)
        if self.pending or self.arrival is not None and self.arrival!=z:
            raise ValueError("Non-contiguous reading")
        self.pending=True
        return self.actor.step(z)

    def learn(self,y):
        if not self.pending:
            raise ValueError("Unpaid feedback")
        self.time+=1
        self.arrival=self.read(y)
        self.actor.learn(self.arrival)
        self.pending=False


class Screened(Yard):
    def __init__(self,namespace,area,i,task,law):
        super().__init__(namespace,area,i,task,"open")
        if law not in ACTIVE or task!="field":
            raise ValueError("Unknown expansion")
        self.law=law

    def external(self,name,roster,saved=None):
        if saved is None:
            groups={worlds.Tape(self.namespace,self.i,t).actor_seed:t for t in worlds.TASKS}
            if len(groups)!=len(worlds.TASKS):
                raise ValueError("Non-unique external streams")
            def build(seed):
                learner=TwoStep(seed) if name=="two" else roster[name](13,2,12,seed)
                tag=f"field:display:one:{self.namespace}:{self.i}:{groups[seed]}"
                return Screen(learner,tag,self.law)
            saved=worlds.bundle(self.namespace,self.i,name,build)
        return super().external(name,roster,saved)


def release(root,plan,key):
    by_mode={}
    for law in plan["laws"]:
        by_mode[law]={}
        for name in plan["methods"]:
            blocks=[]
            for j in range(worlds.BUNDLES):
                filename=root/f"set-{j}-field-{law}-{name}.json.gz"
                header,data=json.loads(gzip.decompress(filename.read_bytes()))
                if header!=[key,"set",j,"field",law,name]:
                    raise ValueError("Wrong panel")
                blocks.append(inspect(data["tapes"],plan["namespace"],j,name))
            by_mode[law][name]=metrics.summary(blocks)
    return by_mode
