"""Test one optional acceleration on two complete open Tide lives.

Receipt and all ordered physical tables must match, not only rewards.
No mode change to ordinary studies. One serial process; order reversed
on the second life. Not precision microbenchmarking.
"""
from copy import deepcopy
from hashlib import sha256
import json
from time import process_time_ns
from unittest.mock import patch

from transfer import postal
from transfer.retarget import Retarget
from transfer.roller import fast,tables
from transfer.tide import Tide
from transfer.weigh import costs
from transfer.witness import RESULTS,canonical,index


def race(case,report,digests,build):
    samples,ticks=[],[]
    identity=sha256()

    def timed(frames,order):
        t=process_time_ns()
        result=build(frames,order)
        samples.append(process_time_ns()-t)
        identity.update(canonical(result))
        return result

    class Subject:
        def __init__(self,*a):
            self.actor=Retarget(*a)
            self.elapsed=0

        def learn(self,y):
            start=process_time_ns()
            self.actor.learn(y)
            self.elapsed=process_time_ns()-start

        def step(self,x):
            start=process_time_ns()
            action=self.actor.step(x)
            ticks.append(self.elapsed+process_time_ns()-start)
            return action

        def __deepcopy__(self,memo):
            # Probe choices still reproduce. Do not time them as actions.
            return deepcopy(self.actor,memo)

    w=Tide(report["plan"]["namespace"],*case[:4])
    with patch.object(postal,"tables",timed):
        row=w.external(case[-1],{case[-1]:Subject})
    checked=sha256(canonical([[report["key"],*case],row])).hexdigest()
    if checked!=digests[case] or len(ticks)!=8192:
        raise ValueError("Did not reproduce the complete paid sample")
    # Table counts include probes (when applicable) and the final call;
    # the outer per-command timer excludes both.
    return dict(sha256=checked,tables_sha256=identity.hexdigest(),
                command_ns=costs(ticks),fit_ns=costs(samples))


def compare():
    import numpy as np
    if not hasattr(np,"bitwise_count"):
        raise ValueError("Need NumPy 2 bit counts for this check")
    raw=(RESULTS/"tide.json").read_bytes()
    receipts=json.loads((RESULTS/"tide-cost.json").read_bytes())
    if not receipts or any(r["summary_sha256"]!=sha256(raw).hexdigest() for r in receipts):
        raise ValueError("Source disagreement")
    report=json.loads(raw)
    digests=index(report,json.loads((RESULTS/"tide-digests.json").read_bytes()))
    output=[]
    for case,pair in ((("short",0,"flat","carry","retarget"),(tables,fast)),
                      (("long",3,"noise","trick","retarget"),(fast,tables))):
        result={build.__name__:race(case,report,digests,build) for build in pair}
        a,b=result["tables"],result["fast"]
        if a["tables_sha256"]!=b["tables_sha256"] or a["fit_ns"]["n"]!=b["fit_ns"]["n"]:
            raise ValueError("Ordered intermediate tables changed")
        output.append(dict(case=case,**result))
    return dict(numpy=np.__version__,pairs=output)


if __name__=="__main__":
    print(json.dumps(compare(),sort_keys=True))
