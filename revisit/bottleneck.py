"""What still costs actual rewards? Forensics, not a second selection score.

Use only schedules with deterministic history transitions. A noncausal
oracle sees the rates, calendar and intervention; it does not see coins.
Never expose these fields to acting code or report this oracle as a
practical competitor.
"""

import argparse
import json
from hashlib import sha256
from math import isclose
from pathlib import Path
from statistics import fmean

from revisit.lives import SETS, TASKS, N, tape
from revisit.scoring import score, unpack
from revisit.track import ACTORS, PART, canonical, lock


def transitions(offer, action, previous):
    return action if offer.toll is not None else previous


def choices(game, changed):
    """Finite schedule optimal Q values. Future jobs count once."""
    tables = []
    nxt = dict.fromkeys((None, 0, 1), 0.0)
    for t in reversed(range(len(game.offers))):
        offer = game.offers[t]
        here = {}
        for previous in nxt:
            eligible = changed and t >= game.cut
            rates = offer.rates(previous, eligible)
            here[previous] = tuple(p + nxt[transitions(offer, a, previous)] for a, p in enumerate(rates))
        nxt = {history: max(q) for history, q in here.items()}
        tables.append(here)
    return list(reversed(tables))


def stage(offer, previous, paid, revealed, elapsed, changed):
    """Classify the opportunity BEFORE seeing the current outcome."""
    if elapsed < 0:
        return "setup"
    if offer.raise_to is None:
        return "other"
    if not changed:
        return "stable"
    if revealed:
        return "after"
    if paid:
        return "ambiguous"
    if offer.toll is not None and previous != offer.main:
        return "access"
    return "wait"


def ledger(game, packed, changed, tables=None):
    """Partition the gap to a clairvoyant policy on one real trajectory.

    `score` is responsible for matching rewards and common prefixes.
    `ambiguous` tracks choices after the first informative attempt but
    before the realized feedback could differ from the unchanged twin.
    `after` starts with the *next* decision. The actor never sees the twin.
    """
    if tables is None:
        tables = choices(game, changed)
    a0, y0, a1, y1 = unpack(packed, len(game.offers))
    actions, rewards = (a1, y1) if changed else (a0, y0)
    previous = None
    paid = revealed = False
    losses = dict.fromkeys(("setup", "other", "stable", "access", "wait", "ambiguous", "after"), 0.0)
    expectation = 0.0
    for t, (offer, table) in enumerate(zip(game.offers, tables, strict=True)):
        a = int(actions[t])
        location = stage(offer, previous, paid, revealed, t - game.cut, changed)
        q = table[previous]
        losses[location] += max(q) - q[a]
        base = offer.rates(previous, False)[a]
        p = offer.rates(previous, changed and t >= game.cut)[a]
        expectation += p
        paid |= base != p
        revealed |= y0[t] != y1[t]
        previous = transitions(offer, a, previous)
    oracle = max(tables[0][None])
    if not isclose(sum(losses.values()), oracle - expectation, abs_tol=1e-8):
        raise ArithmeticError("Lost an opportunity")
    out = dict(losses, expected=expectation, oracle=oracle, earned=rewards.count("1"))
    return {k: 100 * v / len(actions) for k, v in out.items()}


def load(folder, cohort, start, actor):
    """Validate an existing 1.0 bundle before reading its observations."""
    file = folder / f"{actor}-{cohort}-{start:02}.json"
    record = json.loads(file.read_bytes())
    if record.pop("sha256") != sha256(canonical(record)).hexdigest():
        raise ValueError(f"{file}: checksum")
    pairs = record.pop("pairs")
    record.pop("python")
    if len(pairs) != PART * len(TASKS) or record != {
        "agent": actor,
        "set": cohort,
        "offset": start,
        "source": lock(),
    }:
        raise ValueError(f"{file}: identity")
    return pairs


def average(rows):
    if not rows:
        raise ValueError("No matching records")
    return {k: fmean(r[k] for r in rows) for k in rows[0]}


def review(folder, actors):
    # All populations contain the same number of bundles; average
    # per-life rates, not individual decisions from different lengths.
    results = {a: {s: {k: [] for k in TASKS} for s in ("steady", "changed")} for a in actors}
    for cohort in SETS:
        for i in range(0, N, PART):
            blocks = {a: load(folder, cohort, i, a) for a in actors}
            for offset in range(PART):
                for j, scene in enumerate(TASKS):
                    game = tape(cohort, i + offset, scene)
                    tables = [choices(game, changed) for changed in (False, True)]
                    for actor, block in blocks.items():
                        pair = block[offset * len(TASKS) + j]
                        score(game, pair)
                        for changed, branch in enumerate(("steady", "changed")):
                            row = ledger(game, pair, changed, tables[changed])
                            results[actor][branch][scene].append(row)
    for sides in results.values():
        for families in sides.values():
            for scene, rows in families.items():
                families[scene] = average(rows)
            families["all"] = average(list(families.values()))
    return results


def display(results):
    print("Loss to rate oracle per 100 lifetime choices; diagnostic only.")
    print("agent       scene    steady    other |   setup   access     wait    draws    after    other")
    for actor, sides in results.items():
        for scene in (*TASKS, "all"):
            before, after = (s[scene] for s in sides.values())
            vals = [before["stable"], before["other"]]
            vals += [after[k] for k in ("setup", "access", "wait", "ambiguous", "after", "other")]
            print(f"{actor:<11} {scene:<8}", *(f"{v:8.3f}" for v in vals))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--actors", nargs="+", choices=ACTORS, default=["revisit", "views"])
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    report = review(args.folder, args.actors)
    if args.json:
        print(canonical(report).decode())
    else:
        display(report)


if __name__ == "__main__":
    main()
