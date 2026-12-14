"""Why did the new integrated controller miss the changed-pay gate?

Read saved actions and payments. No reruns unless --intervene is set.
Split each payment using its own realized move, not its twin's move.
Totals are points per 100 *changed-tail ticks*, not per decision at a fork.
"""

import argparse
import gzip
import json
from itertools import product
from math import isclose
from pathlib import Path
from statistics import fmean, variance

from occasion.field import DYNAMIC, REGIONS, Field
from occasion.holdout import COUNT, FIRST, stamp
from occasion.study import canonical


def collect(folder, name, area, i):
    path = folder / f"{name}-{area}-{i:02}.gz"
    header, tape = json.loads(gzip.decompress(path.read_bytes()))
    if header != [stamp(), name, area, i]:
        raise ValueError("Wrong receipt")
    return tape


def split(world, tape):
    """Expected pay at old rates + new uplift + realized residual = cash."""
    changed = tape[1]
    commands, bills = changed
    cut = world.cut
    offset = 0
    old = uplift = luck = other = actual = 0.0
    delay = trials = captured = 0
    best_fixed = [0.0] * world.spec.actions
    best_separate = 0.0
    denom = 0
    for j, leg in enumerate(world.legs[:-1]):
        a = int(commands[offset + leg.fork])
        offset += len(leg.frames)
        if j < cut:
            continue
        denom += len(leg.frames)
        terms = world.rates[leg.sign].copy()
        if leg.sign == world.affected:
            trials += 1
            if a == world.target:
                captured += 1
            if not captured:
                delay += 1
            old += terms[a]
            terms[world.target] = world.new
            if a == world.target:
                uplift += world.new - world.rates[leg.sign][a]
        else:
            other += terms[a]
        for k, q in enumerate(terms):
            best_fixed[k] += q
        best_separate += max(terms)
        luck += bills[j] - terms[a]
        actual += bills[j]
    if not isclose(old + uplift + other + luck, actual, abs_tol=1e-8):
        raise ValueError("Missing term")
    row = {"original_rate": old, "added_rate": uplift, "other_sign": other, "noise": luck, "critical": actual}
    # Irrelevant travel and waiting receipts are identical within the
    # pair. Thus differences of the critical terms equal cash differences.
    out = {k: 100 * v / denom for k, v in row.items()}
    out["fixed_penalty"] = 100 * (best_separate - max(best_fixed)) / denom
    out["delay"] = delay
    out["new_choice"] = 100 * captured / trials
    return out


def pair(world, left, right):
    values = [split(world, tape) for tape in (left, right)]
    exact = [world.pair(saved=tape)[1]["improved_post"] for tape in (left, right)]
    if not isclose(values[0]["critical"] - values[1]["critical"], exact[0] - exact[1], abs_tol=1e-8):
        raise ValueError("Does not reconcile")
    shared = world.target == world.best[1 - world.affected]
    if shared != (abs(values[0]["fixed_penalty"]) < 1e-8):
        raise ValueError("Incorrect assignment")
    return dict(shared=shared, **dict(zip(("supported", "linked"), values, strict=True)))


def summarise(rows):
    # Aggregate within whole bundles, then across independent bundles.
    def average(key):
        return fmean(key(item) for item in rows)

    first = rows[0]["supported"]
    out = {"pairs": len(rows)}
    for who in ("supported", "linked"):
        out[who] = {k: average(lambda item, key=k, actor=who: item[actor][key]) for k in first}
    out["delta"] = {k: out["supported"][k] - out["linked"][k] for k in first}
    out["fixed_penalty"] = out["supported"]["fixed_penalty"]
    return out


def diagnostic(folder):
    report = json.loads((folder / "summary.json").read_bytes())
    if report["stamp"] != stamp():
        raise ValueError("Wrong registration")
    all_rows = {}
    for area, i in product(REGIONS, range(FIRST, FIRST + COUNT)):
        left, right = (collect(folder, m, area, i) for m in ("supported", "linked"))
        all_rows[area, i] = [
            pair(Field(area, i, s, namespace="crossing-transfer:1"), left[s], right[s]) for s in DYNAMIC
        ]
    out = {}
    for area, group in product(("all", *REGIONS), ("total", "shared", "exclusive")):
        keep = {}
        for (region, i), bundle in all_rows.items():
            if area != "all" and region != area:
                continue
            if len({item["shared"] for item in bundle}) != 1:
                raise ValueError("Mixed assignment")
            if group != "total" and (group == "shared") != bundle[0]["shared"]:
                continue
            keep[region, i] = bundle
        if not keep:
            continue
        stats = summarise([row for bundle in keep.values() for row in bundle])
        # Areas contribute in proportion to represented bundles, including
        # the deliberate 20:10:10 split within the shared-command stratum.
        cells = {}
        for (region, _), bundle in keep.items():
            cells.setdefault(region, []).append(summarise(bundle)["delta"]["critical"])
        stats["se"] = (sum(variance(v) * len(v) for v in cells.values()) ** 0.5) / len(keep)
        if group == "total":
            measured = report["difference"]["lamp"]["linked"]["post_changed"]
            target = measured["mean"] if area == "all" else measured["groups"][area]
            if not isclose(stats["delta"]["critical"], target, abs_tol=1e-8):
                raise ValueError("Changed panel")
            if area == "all" and not isclose(stats["se"], measured["se"], abs_tol=1e-8):
                raise ValueError("Wrong pairing")
        out[area + "." + group] = stats
    parts = report["difference"]
    for area in REGIONS:

        def get(k, area=area):
            return parts[k]["linked"]["post_changed"]["groups"][area]

        score = fmean(
            (
                get("original"),
                fmean(map(get, ("cash", "travel", "interleaved"))),
                out[area + ".total"]["delta"]["critical"],
            )
        )
        if not isclose(score, get("all"), abs_tol=1e-8):
            raise ValueError("Wrong group weighting")
    return out


def challenge(task):
    """Vary only the last remembered sign; neither clone receives the final bill."""
    from occasion.holdout import ROSTER
    from occasion.lens import fork_choices

    folder, method, area, i = task
    record = collect(folder, method, area, i)
    result = []
    for s in DYNAMIC:
        field = Field(area, i, s, namespace="crossing-transfer:1")
        expected = list(field.best)
        expected[field.affected] = field.target
        actual = fork_choices(field, ROSTER[method], record[s][1], field.spec.encounters - 1)
        result.append((expected[0] == expected[1], actual[0] == actual[1], actual == expected))
    return method, area, result


def intervene(folder, jobs):
    """Two readings under the same prefix; neither copy alters a measurement."""
    from concurrent.futures import ProcessPoolExecutor

    methods = ("supported", "linked")
    tasks = product([folder], methods, REGIONS, range(FIRST, FIRST + COUNT))
    with ProcessPoolExecutor(jobs) as pool:
        rows = list(pool.map(challenge, tasks))
    out = {}
    for area, group, method in product(("all", *REGIONS), ("shared", "exclusive"), methods):
        scores = [
            (same, right)
            for h, p, data in rows
            if h == method and area in ("all", p)
            for shared, same, right in data
            if (group == "shared") == shared
        ]
        if not scores:
            continue
        out[area + "." + group + "." + method] = {
            "pairs": len(scores),
            "same_command": sum(x for x, _ in scores),
            "both_correct": sum(y for _, y in scores),
        }
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument(
        "--intervene", action="store_true", help="rerun only the last sign test on the changed lamp histories"
    )
    p.add_argument("--jobs", choices=range(1, 7), type=int, default=4)
    args = p.parse_args()
    result = intervene(args.folder, args.jobs) if args.intervene else diagnostic(args.folder)
    print(canonical(result).decode())
