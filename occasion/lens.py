"""Two diagnostics, outside the frozen gates: reconcile every bill and change only the lamp."""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from itertools import product
from pathlib import Path
from statistics import fmean, variance

from occasion.field import COUNT, DYNAMIC, REGIONS, STABLE, Field
from occasion.study import METHODS, SIZE, canonical, estimate, fingerprint


def records(folder, methods):
    for method, area, j in product(methods, REGIONS, range(0, COUNT, SIZE)):
        path = folder / f"{method}-{area}-{j:02}.gz"
        key, tapes = json.loads(gzip.decompress(path.read_bytes()))
        if key != [fingerprint(), method, area, j]:
            raise ValueError("Wrong source, policy or population")
        for (i, s), ledger in zip(product(range(j, j + SIZE), DYNAMIC + STABLE), tapes, strict=True):
            if s in DYNAMIC:
                yield (method, area, i, s, ledger)


def audit(task):
    method, area, i, s, ledger = task
    world = Field(area, i, s)
    parts = {k: 0.0 for k in ("before", "stable", "improved", "other", "luck")}
    actual = 0.0
    if len(ledger) != 2:
        raise ValueError("Both lives needed")
    for changed, (sequence, bills) in enumerate(ledger):
        boundary = 0
        for t, leg in enumerate(world.legs[:-1]):
            a = int(sequence[boundary + leg.fork])
            boundary += len(leg.frames)
            post = t >= world.cut
            focus = leg.sign == world.affected
            role = "before" if not post else ("stable" if not changed else ("improved" if focus else "other"))
            r = world.rates[leg.sign][a]
            if changed and post and focus and a == world.target:
                r = world.new
            draws = leg.draws[a % len(leg.draws)]
            realized = sum(q < r for q in draws) / len(draws) if draws else r
            if realized != bills[t]:
                raise ValueError("Critical bill mismatch")
            other = sum(leg.values[: leg.bill]) + sum(leg.values[leg.bill + 1 :])
            actual += other + realized
            parts["luck"] += realized - r
            parts[role] += other + r
        if boundary != len(sequence) or boundary != world.total or len(bills) != world.spec.encounters:
            raise ValueError("Wrong paid horizon")
    parts["whole"] = actual
    return (method, area, i, s), {k: 50 * v / world.total for k, v in parts.items()}


def account(folder):
    docs = json.loads((folder / "summary.json").read_bytes())
    amounts = dict(audit(t) for t in records(folder, METHODS))
    for m in METHODS:
        cash = fmean(v["whole"] for k, v in amounts.items() if k[0] == m)
        if abs(cash - docs["scores"]["dynamic"][m]["earned"]["mean"]) > 1e-10:
            raise ValueError(f"Does not reconcile: {m}")
    changes = {}
    for rival in METHODS:
        if rival == "occasion":
            continue
        parts = {}
        for k in next(iter(amounts.values())):

            def gain(area, i, key=k, m=rival):
                return fmean(
                    amounts["occasion", area, i, s][key] - amounts[m, area, i, s][key] for s in DYNAMIC
                )

            parts[k] = estimate(gain)
        total = parts["whole"]["mean"]
        if abs(total - sum(v["mean"] for k, v in parts.items() if k != "whole")) > 1e-10:
            raise ValueError("Lost or repeated amounts")
        changes[rival] = parts
    return {"account": changes, "backoff": backoff(folder)}


def backoff(folder):
    """Secondary only. Same arm was either good or poor under the other sign."""
    cases = {}
    for m, p, i, s, ledger in records(folder, ("occasion", "no_borrow")):
        if p == "reed":
            continue
        game = Field(p, i, s)
        present = game.target == game.best[1 - game.affected]
        if present != (i % 2 == 0):
            raise ValueError("Donor assignment mismatch")
        both = game.pair(saved=ledger)[1]
        cases[m, p, i, s] = both
    info = {}
    for label, parity in (("also_good", 0), ("also_poor", 1)):
        out = {}
        for k in ("earned", "post_use", "delay", "joint", "stable"):
            groups = {}
            for p in ("clay", "dune"):
                groups[p] = [
                    fmean(cases["occasion", p, i, s][k] - cases["no_borrow", p, i, s][k] for s in DYNAMIC)
                    for i in range(parity, COUNT, 2)
                ]
            center = fmean(fmean(v) for v in groups.values())
            error = sum(variance(v) / len(v) for v in groups.values()) ** 0.5 / len(groups)
            out[k] = [center, center - 2 * error, center + 2 * error]
        info[label] = out
    return info


def fork_choices(world, build, tape, t):
    """For a specified encounter, fork only the earlier observation.

    Both histories start immediately *before* seeing the lamp. Commands
    in the pause may differ, but no pause command affects the signal or
    its payment. Stop both branches before any payment for their fork.
    """
    actor = build(5, world.spec.actions, world.index, world.seed)
    real, cash = tape
    pointer = 0
    previous = 0.5
    for j in range(t):
        leg = world.legs[j]
        path = list(leg.frames)
        for k, label in enumerate(path):
            x = world.see(label, previous)
            if pointer:
                actor.learn(x)
            a = actor.step(x)
            if str(a) != real[pointer]:
                raise ValueError("Prefix does not replay")
            if k == leg.fork:
                path[-1] = 12 + world.routing[a]
            previous = cash[j] if k == leg.bill else leg.values[k]
            pointer += 1
    leg = world.legs[t]
    lamp = leg.frames.index(leg.sign)
    for k in range(lamp):
        x = world.see(leg.frames[k], previous)
        actor.learn(x)
        if str(actor.step(x)) != real[pointer + k]:
            raise ValueError("Approach does not replay")
        previous = leg.values[k]

    def choose(copy, sign):
        last = previous
        for k in range(lamp, leg.fork + 1):
            x = world.see(sign if k == lamp else leg.frames[k], last)
            copy.learn(x)
            a = copy.step(x)
            if sign == leg.sign and str(a) != real[pointer + k]:
                raise ValueError("Factual fork did not reproduce")
            if k == leg.fork:
                return a
            last = leg.values[k]

    return [choose(deepcopy(actor), 0), choose(actor, 1)]


def shadow(task):
    method, area, i, s, ledger = task
    world = Field(area, i, s)
    pair = fork_choices(world, METHODS[method], ledger[0], world.cut - 1)
    return (method, area, i, s), dict(
        both=100 * float(pair == world.best),
        changed=100 * float(pair[0] != pair[1]),
        either=50 * sum(a == b for a, b in zip(pair, world.best, strict=True)),
    )


def sensitivity(folder, jobs):
    methods = ("occasion", "ordered", "bag", "linked")
    with ProcessPoolExecutor(jobs) as pool:
        data = dict(pool.map(shadow, records(folder, methods), chunksize=4))
    return {
        m: {
            k: estimate(lambda p, i: fmean(data[m, p, i, s][k] for s in DYNAMIC))
            for k in ("both", "changed", "either")
        }
        for m in methods
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("cash", "shadow"))
    p.add_argument("folder", type=Path)
    p.add_argument("--jobs", type=int, choices=range(1, 7), default=4)
    args = p.parse_args()
    data = account(args.folder) if args.mode == "cash" else sensitivity(args.folder, args.jobs)
    print(canonical(data).decode())
