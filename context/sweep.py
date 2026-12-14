"""Onset sensitivity from stable receipts alone. No post-observation claims."""

import gzip
import json
from bisect import bisect_left
from pathlib import Path
from statistics import fmean

from context.run import identify


def counts(world, tape, target):
    _, choices, _ = world.life(False, saved=tape)
    n = world.spec.encounters
    starts = range(2 * n // 5, 3 * n // 5 + 1)
    times = [t for t, leg in enumerate(world.legs[:-1]) if leg.sign == world.affected]
    probes = [k for k, t in enumerate(times) if choices[t] == target]
    different = []
    for k in probes:
        t = times[k]
        rolls = world.legs[t].draws[target if world.spec.separate else 0]
        new = fmean(z < world.new for z in rolls) if rolls else world.new
        if new != tape[1][t]:
            different.append(k)

    def wait(start, events):
        i = bisect_left(events, start)
        return (events[i] if i < len(events) else len(times)) - start

    cuts = [bisect_left(times, c) for c in starts]
    average = fmean(wait(c, probes) for c in cuts)
    evidence = fmean(wait(c, different) for c in cuts)
    gap = max(world.rates[world.affected]) - world.rates[world.affected][target]
    tail = sum(t >= starts[0] for t in times)
    rate = sum(times[k] >= starts[0] for k in probes) / tail
    missed = 100 * fmean(not different or different[-1] < c for c in cuts)
    return {
        "delay": average,
        "evidence": evidence,
        "no_evidence": missed,
        "rate": 100 * rate,
        "cost": 100 * rate * gap,
    }


def analyze(path):
    panel, key = identify("share")
    data = {}
    for i in range(panel.COUNT):
        w = panel.fixture(i)
        targets = (w.best[1 - w.affected], next(a for a in range(w.spec.actions) if a not in w.best))
        for name in panel.ROSTER:
            p = path / f"{i:04d}-{name}.gz"
            tag, tapes, _ = json.loads(gzip.decompress(p.read_bytes()))
            if tag != [key, i, name]:
                raise ValueError(f"Stale ticket: {p.name}")
            data[name, i] = {c: counts(w, tapes[0], a) for c, a in zip(panel.CASES, targets, strict=True)}

    def collect(case, name, contrast=False):
        result = {}
        for metric in data[name, 0][case]:
            v = [data[name, i][case][metric] for i in range(panel.COUNT)]
            if contrast:
                v = [data["meter", i][case][metric] - x for i, x in enumerate(v)]
            result[metric] = panel.estimate(v)
        return result

    return {
        "levels": {c: {h: collect(c, h) for h in panel.ROSTER} for c in panel.CASES},
        "delta": {c: {h: collect(c, h, True) for h in panel.ROSTER if h != "meter"} for c in panel.CASES},
    }


if __name__ == "__main__":
    import sys

    print(json.dumps(analyze(Path(sys.argv[1])), indent=2, sort_keys=True))
