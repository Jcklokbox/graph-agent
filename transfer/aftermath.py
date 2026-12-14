"""Separate missed chances before the first differing bill from misses after it.

Never condition the sample on whether a difference occurred. The flag is
an evaluator's comparison of paid twins, not an observation of a changed
law by the actor. After the first difference their histories may diverge.
"""
from pathlib import Path
from statistics import fmean

from transfer.panel import panel
from transfer.world import Mirror


def split_misses(world, data):
    fixed, live = data["tapes"]
    f = world.field
    first = next((t for t, (a,b) in enumerate(zip(fixed[1], live[1], strict=True)) if a != b), None)
    if first is not None and first < f.cut:
        raise ValueError("Bill diverged before the change")
    offset = 0
    before = after = taken = 0
    for t, leg in enumerate(f.legs[:-1]):
        command = int(live[0][offset + leg.fork])
        eligible = t >= f.cut and leg.sign == f.affected
        if t == first and not (eligible and command == f.target):
            raise ValueError("Different receipt without buying the improved target")
        if eligible:
            if command == f.target:
                taken += 1
            elif first is None or t < first:
                before += 1
            else:
                after += 1
        offset += len(leg.frames)
    n = taken + before + after
    if abs(100*taken/n-data["score"]["post_use"]) > 1e-8:
        raise ValueError("Exposure mismatch")
    return (100*taken/n,100*before/n,100*after/n,int(first is None))


def summary(directory, tasks):
    plan, rows = panel(Path(directory))
    data = {}
    last = None
    for (a,i,t,l,m), row in rows.items():
        if tasks and t not in tasks:
            continue
        if last != (a,i,t,l):
            last = (a,i,t,l)
            w = Mirror(plan["namespace"],a,i,t,l)
        data.setdefault((l,m),[]).append(split_misses(w,row))
    print("law policy | bought pre-loss post-loss | never-different lives")
    for (law,method), values in sorted(data.items()):
        u,v,w,q = zip(*values,strict=True)
        print(law,method,*[round(fmean(x),2) for x in (u,v,w)],sum(q),"/",len(values))


if __name__ == "__main__":
    import sys
    summary(sys.argv[1],sys.argv[2:])
