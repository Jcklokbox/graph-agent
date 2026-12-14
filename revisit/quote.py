"""Hold learned experience fixed. Would just a different price cue change the decision?

Read-only shadow actions receive no observations and never update the
live policy. Do not score a hypothetical reward. The live prefix must be identical to the original ledger, including its payments.
"""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
from statistics import fmean

from revisit.contest import COHORTS, PART, check, games, signature
from revisit.contest_actors import build
from revisit.lives import N, play
from revisit.report import estimate
from revisit.scoring import pack, score
from revisit.track import canonical

LENGTH = 16


def coordinate(g):
    choices = [j for j in range(3) if len({o.frame[j] ^ int(o.cheap) for o in g.offers[: g.cut]}) == 1]
    if len(choices) != 1:
        raise ValueError("No unique cue bit")
    return choices[0]


def known(hist):
    # Relative observed results only. The shared challenger was tried twice
    # and scored worse than the incumbent at each of its two prices.
    if len(hist["challenger"]) < 2 or not hist["dear"] or not hist["cheap"]:
        return False
    return fmean(hist["challenger"]) < min(fmean(hist[x]) for x in ("dear", "cheap"))


def prior(d, option):
    p = d.before_clock
    return 0.5 if abs(p[0] - p[1]) <= 1.0e-12 else float(p[option] > p[1 - option])


def matched(g, receipt, create):
    score(g, receipt)
    j = coordinate(g)
    records = []
    hist = defaultdict(list)
    who = create(g.identity)
    x = (*g.offers[0].frame, 0.5)
    aa, yy = [], []
    for t, o in enumerate(g.offers[: g.cut]):
        old = o.main
        if t >= g.cut - LENGTH:
            alternatives = []
            for index in (j, (j + 1) % 3, (j + 2) % 3):
                shadow = deepcopy(who)
                alternate = list(x)
                alternate[index] = 1 - x[index]
                other = shadow.step(tuple(alternate))
                alternatives.append((int(other != old), shadow.last_decision))
        a = who.step(x)
        if t >= g.cut - LENGTH:
            actual = (int(a != old), who.last_decision)
            cheap, dear = (actual, alternatives[0]) if o.cheap else (alternatives[0], actual)
            net = cheap[0] - dear[0]
            records.append(
                {
                    "cheap": cheap[0],
                    "dear": dear[0],
                    "proper": int(net == 1),
                    "reversed": int(net == -1),
                    "net": net,
                    "before_age": prior(cheap[1], 1 - old) - prior(dear[1], 1 - old),
                    "noise": fmean(q[0] != actual[0] for q in alternatives[1:]),
                    "known": known(hist),
                }
            )
        r = int(g.coins[t][a] < o.rates(None, False)[a])
        hist["challenger" if a != old else "cheap" if o.cheap else "dear"].append(r)
        x = (*g.offers[t + 1].frame, r)
        who.learn(x)
        aa.append(str(a))
        yy.append(str(r))
    # Confirm all live actions up to the boundary and the unmodified control.
    stable = play(g, create, False)
    if (
        pack(stable) != receipt[: len(receipt) // 2]
        or stable[0][: g.cut] != "".join(aa)
        or stable[1][: g.cut] != "".join(yy)
    ):
        raise ArithmeticError("Live decisions differed from the locked study")
    return records


def part(job):
    folder, s, i = job
    data = json.loads((folder / f"candidate-{s}-{i:02d}.json").read_bytes())
    rows = check(data, {"participant": "candidate", "cohort": s, "start": i, "source": signature()})
    create = build("candidate")
    return s, [
        matched(g, r, create)
        for ((_, _, f), g), r in zip(games(s, i).items(), rows, strict=True)
        if f == "tariff"
    ]


def report(folder, jobs):
    todo = [(folder, s, i) for s in COHORTS for i in range(0, N, PART)]
    results = {s: [] for s in COHORTS}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for s, block in pool.map(part, todo):
            results[s].extend(block)
    states = [x for group in results.values() for life in group for x in life]
    if any(len(bundle) != N for bundle in results.values()) or len(states) != N * len(COHORTS) * LENGTH:
        raise ValueError("Missing comparison")
    familiar = [x for x in states if x["known"]]

    def one(metric):
        value = estimate(
            {s: [100 * fmean(x[metric] for x in life) for life in group] for s, group in results.items()}
        )
        value.pop("floor")
        return value

    return {
        "source": signature(),
        "total_states": len(states),
        "lives": len(COHORTS) * N,
        "all": {k: one(k) for k in states[0]},
        "known_states": len(familiar),
        "known": {k: 100 * fmean(x[k] for x in familiar) for k in states[0]} if familiar else {},
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--jobs", type=int, choices=range(1, 9), default=1)
    args = cli.parse_args()
    print(canonical(report(args.folder, args.jobs)).decode())


if __name__ == "__main__":
    main()
