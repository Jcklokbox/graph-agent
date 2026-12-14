"""A physical intervention: sometimes a working connection misfires.

Distinguish this matched, paid experiment from editing a recovered
learner's predictor at one previous frame.
"""
from hashlib import sha256
from itertools import product
from random import Random
import gzip
import json
from transfer.junction import Junction,PLAN as FAMILY,verify_junction

PLAN=dict(FAMILY,namespace="contact:open:noise",domain="spark",calendars=(0,1),
          tasks=tuple(f"{s}_{t}" for s in ("clean","noisy") for t in FAMILY["tasks"]))


class Spark(Junction):
    def __init__(self,namespace,area,index,task,law):
        mode,t=task.split("_")
        if mode not in ("clean","noisy"):
            raise ValueError("Unknown connection")
        super().__init__(namespace,area,index,t,law)
        self.noisy=mode=="noisy"
        noise=Random(sha256(f"{namespace}/{area}/{index}/noise".encode()).digest())
        self.errors=[noise.randrange(50)==0 for _ in range(self.count)]
        # Require simultaneous availability in BOTH twins at first purchase.
        while True:
            _,h,_,_,_=self.stream[self.cut]
            prior=self.stream[self.cut-2]
            relay=prior[3][1]
            g=prior[2][0]^(self.orientation<0) if relay else self.stream[self.cut-1][2][1]
            if not g and not h and not (relay and self.errors[self.cut-1]):
                break
            self.cut+=1
        self.changed=tuple(i for i in range(self.count) if self.errors[i] and (
            self.start[2] if not i else self.switches(i-1)[1]))

    def advance(self,i,a,state):
        g,m,r,d=super().advance(i,a,state)
        return (1-g if self.noisy and state[2] and self.errors[i] else g,m,r,d)

    def external(self,name,roster,saved=None):
        row=super().external(name,roster,saved)
        if saved is None:
            row["extra"].update(pre_errors=sum(i<self.cut for i in self.changed) if self.noisy else 0,
                                errors=len(self.changed) if self.noisy else 0)
        return row


def verify_spark(root,p,key):
    data=verify_junction(root,p,key,Spark)
    pairs=prefix=0
    for a,i,t,l,m in product(p["areas"],p["calendars"],FAMILY["tasks"],p["laws"],p["methods"]):
        histories=[]
        for mode in ("clean","noisy"):
            task=f"{mode}_{t}"
            w=Spark(p["namespace"],a,i,task,l)
            file=root/f"{a}-{i}-{task}-{l}-{m}.json.gz"
            histories.append((w,json.loads(gzip.decompress(file.read_bytes()))[1]["tapes"]))
        (u,a0),(v,a1)=histories
        if (u.noisy or not v.noisy or (u.cut,u.start,u.stream,u.errors,u.seed,u.rolls,u.order,u.offset,u.v)!=(
                v.cut,v.start,v.stream,v.errors,v.seed,v.rolls,v.order,v.offset,v.v)):
            raise ValueError("Mismatched tests")
        n=(u.changed[0]+1) if u.changed else u.count
        if any(a0[j][:n]!=a1[j][:n] for j in (0,1)):
            raise ValueError("Changed before the first possible error")
        if n>u.cut and a0[2]!=a1[2]:
            raise ValueError("Diverged before seeing an error")
        prefix+=n
        pairs+=1
    return dict(**data,noise_pairs=pairs,noise_prefix=prefix)
