"""Observe fit memory separately from serial latency and paid behavior.

Two previously exposed complete lives at another input width. All
ordered fit outputs must agree, all life digests must match the P100
registration, not just each other. Synthetic worst width is a single
generated example, NOT a proof of a worst-case memory bound.
"""
import gc
from hashlib import sha256
import json
from time import process_time_ns
import tracemalloc
from unittest.mock import patch

from transfer import postal
from transfer.invite import Invite
from transfer.prospect import Pocket
from transfer.roller import fast,layout,tables
from transfer.test_roller import history
from transfer.weigh import costs
from transfer.witness import RESULTS,canonical,index


def memory(build,data):
    layout.cache_clear()
    def one():
        gc.collect()
        tracemalloc.start()
        try:
            out=build(data,4)
            now,peak=tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        return out,dict(retained=now,peak=peak)
    a,cold=one()
    b,warm=one()
    if a!=b:
        raise ValueError("Repeated fit differed")
    return a,dict(cold=cold,warm=warm)


def measure(case,build,report,expected):
    times=[]
    tables_hash=sha256()

    def select(frames,k):
        t=process_time_ns()
        answer=build(frames,k)
        times.append(process_time_ns()-t)
        tables_hash.update(canonical(answer))
        return answer

    w=Invite(report["plan"]["namespace"],*case[:-1])
    layout.cache_clear()
    with patch.object(postal,"tables",select):
        t=process_time_ns()
        row=w.external(case[-1],{case[-1]:Pocket})
        elapsed=process_time_ns()-t
    h=sha256(canonical([[report["key"],*case],row])).hexdigest()
    if h!=expected:
        raise ValueError("Paid record mismatch")
    return dict(cell=h,ordered=tables_hash.hexdigest(),all_ns=elapsed,fit_ns=costs(times))


def main():
    import numpy as np
    if not hasattr(np,"bitwise_count"):
        raise ValueError("Test requires NumPy 2 bit counts")
    source=(RESULTS/"invite.json").read_bytes()
    costs=json.loads((RESULTS/"invite-cost.json").read_bytes())
    if not costs or any(c["summary_sha256"]!=sha256(source).hexdigest() for c in costs):
        raise ValueError("Source disagreement")
    report=json.loads(source)
    digests=index(report,json.loads((RESULTS/"invite-digests.json").read_bytes()))
    tracemalloc.start()
    try:
        scratch=np.ones(2**20,np.uint8)
        if tracemalloc.get_traced_memory()[0]<scratch.nbytes:
            raise ValueError("NumPy allocations not observed")
    finally:
        tracemalloc.stop()
    timings=[]
    for case,order in ((("short",0,"free","add","pocket"),(tables,fast)),
                       (("long",3,"free","cross","pocket"),(fast,tables))):
        z={op.__name__:measure(case,op,report,digests[case]) for op in order}
        if z["fast"]["ordered"]!=z["tables"]["ordered"]:
            raise ValueError("Physical table mismatch")
        timings.append(dict(case=case,**z))
    traced={}
    for d in (3,9,13,16):
        frames=history(d,1024,3)
        a,old=memory(tables,frames)
        b,new=memory(fast,frames)
        if a!=b:
            raise ValueError("Unequal synthetic fit")
        traced[d]=dict(tables=old,fast=new)
    return dict(numpy=np.__version__,timings=timings,traced=traced)


if __name__=="__main__":
    print(json.dumps(main(),sort_keys=True))
