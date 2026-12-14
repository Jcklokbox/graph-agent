"""Diagnosis on paid histories only. Later detector scores are not new rollouts."""
from collections import Counter
from pathlib import Path
from statistics import fmean

from transfer.panel import panel
from transfer.quotient import direction, pack
from transfer.symmetry import stabilizer
from transfer.world import Mirror


def observed(world,tape):
    words, possible = [], set()
    f = world.field
    for leg in f.legs[:-1]:
        turn = int(tape[len(words)+leg.fork])
        for frame in leg.frames:
            allowed = [12+j for j in f.routing] if frame is None else [frame]
            possible.update(pack(world.encode(f.frames[u], b)) for u in allowed for b in (0,1))
            displayed = 12+f.routing[turn] if frame is None else frame
            words.append(world.encode(f.frames[displayed], world.side[len(words)]))
    if len(words) != len(tape) or world.direction not in stabilizer(possible):
        raise ValueError("Generator mismatch")
    return words, len(stabilizer(possible))


def classify(world, words, n):
    candidate = direction(words[:n])
    if candidate == world.direction:
        return "match"
    return "abstain" if candidate is None else "wrong"


def summary(folder, method):
    if method not in ("fiber","fresh","pivot"):
        raise ValueError("This diagnostic is for a one-look detector")
    plan, rows = panel(Path(folder))
    stats = Counter()
    coverage = Counter()
    selected, missed = [], []
    for (a,i,t,l,m), row in rows.items():
        if m != method or not l.startswith("axis_") or l == "axis_still":
            continue
        w = Mirror(plan["namespace"],a,i,t,l)
        words, size = observed(w,row["tapes"][0][0])
        coverage[size] += 1
        status = classify(w,words,64)
        if int(status == "match") != row["extra"]["drop_extra"]:
            raise ValueError("Not the detector used in the paid history")
        (selected if status == "match" else missed).append(row["score"]["hold"])
        stats[size,status,classify(w,words,128),classify(w,words,256),classify(w,words,None)] += 1
    print("Nonzero full-support masks; matched cases not independent:",dict(coverage))
    print("support,64,128,256,end: count")
    for k,n in sorted(stats.items()):
        print(*k,n)
    for title,subset in (("chosen correctly",selected),("other",missed)):
        print(title,"count",len(subset),"mean hold",round(fmean(subset),2) if subset else None)


if __name__ == "__main__":
    import sys
    summary(sys.argv[1],sys.argv[2])
