"""A user-facing decision, a public replay, and the price of keeping it.

Not a new life. Times include interpreter and on-demand imports during
each call, not input construction, presentation, retained-size snapshots,
probes or the final payment-only call. Use one BLAS thread. Do not treat
one latency sample as a throughput guarantee.
"""
from copy import deepcopy
from hashlib import sha256
import json
from math import ceil
from statistics import fmean
import sys
from time import process_time_ns

from transfer.desk import Teller
from transfer.stream import Stream
from transfer.tide import Tide
from transfer.trace_return import attest
from transfer.witness import RESULTS,canonical,index


def retained(root):
    """Reachable Python objects, sharing counted once; not peak or process RSS."""
    seen=set()
    def take(v):
        if id(v) in seen or isinstance(v,type) or callable(v):
            return 0
        seen.add(id(v))
        total=sys.getsizeof(v)
        if isinstance(v,dict):
            return total+sum(take(k)+take(x) for k,x in v.items())
        if isinstance(v,(set,list,tuple,frozenset)) or type(v).__name__=="deque":
            return total+sum(map(take,v))
        if hasattr(v,"__dict__"):
            total+=take(vars(v))
        for cls in type(v).__mro__:
            slots=vars(cls).get("__slots__",())
            for name in (slots,) if isinstance(slots,str) else slots:
                if name not in ("__dict__","__weakref__") and hasattr(v,name):
                    total+=take(getattr(v,name))
        return total
    return take(root)


def costs(ticks):
    order=sorted(ticks)
    def at(p):
        return order[ceil(p*len(order))-1]
    return dict(n=len(order),mean=round(fmean(order)),median=at(.50),p95=at(.95),p99=at(.99),maximum=order[-1])


class Observer:
    def __init__(self,n,a,v,seed,*,small):
        self.stream=None if small else Stream(n,v,seed)
        self.actor=self.stream.actor if self.stream else Teller(n,a,v,seed)
        self.bill=None
        self.times=[]
        self.samples={}
        self.conflict=self.reversal=self.followed=0
        self.first=None

    def __deepcopy__(self,memo):
        # At a probe, the prior observation was consumed and the prior
        # command still awaits payment. Do not meter the unreal branch.
        if self.bill is not None:
            raise ValueError("Not at a probe boundary")
        return deepcopy(self.actor,memo)

    def learn(self,x):
        if self.bill is not None:
            raise ValueError("Missing command")
        self.bill=x

    def step(self,x):
        if self.times and self.bill!=x:
            raise ValueError("The next observation was not the receipt")
        begin=process_time_ns()
        if self.stream is not None:
            action=self.stream(x)
        else:
            if self.bill is not None:
                self.actor.learn(self.bill)
            action=self.actor.step(x)
        self.times.append(process_time_ns()-begin)
        self.bill=None
        j=len(self.times)
        if j in (1,128,512,1024,2048,4096,8192):
            self.samples[j]=retained(self.actor)
        if self.stream is not None:
            d=self.actor.last_decision
            money=d.current+d.delayed
            if money*d.access<0:
                self.conflict+=1
                if money*d.total<0:
                    self.reversal+=1
                    if d.total*(2*action-1)>0:
                        self.followed+=1
                        if self.first is None:
                            self.first=self.stream.decision()
        return action

    def finish(self):
        self.actor.learn(self.bill)
        return dict(ns=costs(self.times),refresh_ns=costs(self.times[128::128]),
                    reachable_bytes=self.samples)


def run(name):
    raw=(RESULTS/"tide.json").read_bytes()
    receipts=json.loads((RESULTS/"tide-cost.json").read_bytes())
    if not receipts or any(r["summary_sha256"]!=sha256(raw).hexdigest() for r in receipts):
        raise ValueError("Source control mismatch")
    report=json.loads(raw)
    digests=index(report,json.loads((RESULTS/"tide-digests.json").read_bytes()))
    case=("short",0,"flat","carry",name)
    w=Tide(report["plan"]["namespace"],*case[:4])
    def observe(*args):
        nonlocal a
        a=Observer(*args,small=name=="teller")
        return a
    a=None
    row=w.external(name,{name:observe})
    result=a.finish()
    exact=sha256(canonical([[report["key"],*case],row])).hexdigest()
    if exact!=digests[case]:
        raise ValueError("Did not match the exposed life")
    result.update(case=case,sha256=exact)
    if name=="retarget":
        result.update(conflicts=a.conflict,reversed=a.reversal,followed=a.followed,
                      first_followed=a.first)
    return result


if __name__=="__main__":
    print(json.dumps(dict(recall=attest(),retarget=run("retarget"),teller=run("teller")),sort_keys=True))
