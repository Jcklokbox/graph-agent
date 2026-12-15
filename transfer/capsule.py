"""Build a runnable, read-only worked example with no legacy imports in its controller.

Public checkout: PYTHONPATH=development OPENBLAS_NUM_THREADS=1 python -B -m transfer.capsule
Pass --write NEW_FOLDER to additionally create a minimal research package.
No network, version control or training parameters are required to rebuild it.
"""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path

from transfer.adaptive import Adaptive
from transfer.exchangeback import ExchangeBack
from transfer.exhibit import entry
from transfer.playback import replay
from transfer.witness import canonical

FILES=("__init__","dynamics","station","postal","quotes","joint","coherent",
       "worker","reassign","contradiction","adaptive","roller","playback",
       "test_worker","test_adaptive","test_contradiction")
FIRST=("short",0,"drift","return","amendment")


def one(item):
    case,batched,folder=item
    report,digest=entry("exposureclock",case)
    w=ExchangeBack(report["plan"]["namespace"],*case[:-1])
    # First ticket of each matched 113..160 interval, whether correct or not.
    samples=[w.tickets[i]+1 for i in (112,272,432)]
    readers=[]
    frames=[]
    trace=[]
    starts=[]
    def save(x):
        buf="".join("." if v==.5 else str(int(v)) for v in x)
        if tuple(.5 if s=="." else int(s) for s in buf)!=tuple(x):
            raise ValueError("Frame encoding")
        frames.append(buf+"\n")

    class Adapter:
        def __init__(self,*args):
            self.live=Adaptive(*args,batched=batched)
            self.pending=None
            starts.append(args)
            readers.append(self)

        def __deepcopy__(self,memo):
            if self.pending is not None:
                raise ValueError("Intervention order")
            return deepcopy(self.live,memo)

        def step(self,x):
            if self.live.pending is not None and x!=self.pending:
                raise ValueError("Unexpected payment frame")
            self.pending=None
            save(x)
            action=self.live(x)
            explain=self.live.decision()
            if explain["action"]!=action or explain["tick"]!=len(frames):
                raise ValueError("Decision trace")
            if explain["tick"] in samples:
                trace.append(explain)
            return action

        def learn(self,x):
            if self.pending is not None:
                raise ValueError("Duplicate bill")
            self.pending=x

    label=case[-1]
    data=w.external(label,{label:Adapter})
    adapter,=readers
    save(adapter.pending)
    adapter.live.learn(adapter.pending)
    checked=sha256(canonical([[report["key"],*case],data])).hexdigest()
    if checked!=digest or len(trace)!=3 or adapter.live.steps!=w.count:
        raise ValueError("Open receipt did not reproduce")
    result=dict(receipt=digest,case=case,batched=batched,steps=w.count)
    if case==FIRST:
        result["example"]=trace
    if folder is not None:
        if case!=FIRST or batched:
            raise ValueError("Only the registered first example can be packaged")
        root=Path(__file__).parent
        (folder/"transfer").mkdir(parents=True)
        for name in FILES:
            f=root/(name+".py")
            (folder/"transfer"/f.name).write_bytes(f.read_bytes())
        size,n,v,seed=starts[0]
        raw="".join(frames).encode("ascii")
        spec=dict(width=size,value_index=v,seed=seed,ticks=samples,count=w.count,
                  case=case,study="exposureclock",cell_digest=digest,
                  frames=sha256(raw).hexdigest(),actions=sha256(data["tapes"][0].encode("ascii")).hexdigest())
        (folder/"frames.txt").write_bytes(raw)
        (folder/"trace.json").write_bytes(canonical(spec))
        if replay(folder)!=trace or replay(folder,True)!=trace:
            raise ValueError("Packaged input mismatch")
        result["stream"]=spec["frames"]
        result["commands"]=spec["actions"]
    return result


def main(folder,audit):
    if folder is not None and folder.exists():
        raise ValueError("Use a new directory")
    first=one((FIRST,False,folder))
    rows=[first]
    if audit:
        jobs=[]
        for a in ("short","long"):
            for i in range(8):
                for t,l in (("drift","return"),("plain","unchanged")):
                    case=(a,i,t,l,"amendment")
                    if case!=FIRST:
                        jobs.append((case,False,None))
                    if i in (0,3):
                        jobs.append((case,True,None))
        with ProcessPoolExecutor(max_workers=4) as pool:
            rows.extend(pool.map(one,jobs))
    return dict(cases=len(rows),paid=sum(r["steps"] for r in rows),
                batched=sum(r["batched"] for r in rows),first=first,
                command_only_replays=2 if folder is not None else 0,
                matched=sha256(canonical([r["receipt"] for r in rows])).hexdigest())


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--write",type=Path)
    p.add_argument("--audit",action="store_true")
    a=p.parse_args()
    if os.environ.get("GA_OUTPUT") and not (a.write or a.audit):
        a.write=Path(os.environ["GA_OUTPUT"])/"capsule-lab"
        a.audit=True
    print(json.dumps(main(a.write,a.audit),sort_keys=True,allow_nan=False))
