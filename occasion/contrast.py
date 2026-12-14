"""When a new choice is exclusive to one history, did rechecking preserve the other?

A third action makes it impossible to pass by always repeating the new winner.
This read-only diagnostic neither selects a model nor affects its earned score.
"""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import fmean, variance

from occasion.field import Field
from occasion.lens import fork_choices
from occasion.relay import COUNT, DYNAMIC, METHODS, REGIONS, Prefix, stamp
from occasion.study import canonical


def audit(task):
    directory, method, area, i = task
    path = directory / f"{method}-{area}-{i:02}.gz"
    header, record = json.loads(gzip.decompress(path.read_bytes()))
    if header != [stamp(), area, i, method]:
        raise ValueError("Wrong receipt")
    rows = []
    for mode in DYNAMIC:
        world = Field(area, i, mode, namespace="crossing-transfer:1")
        changed = world.best.copy()
        changed[world.affected] = world.target
        branch = METHODS[method] or Prefix
        left, right = record[mode]
        before = fork_choices(world, branch, left, world.cut - 1)
        steady = fork_choices(world, branch, left, world.spec.encounters - 1)
        improved = fork_choices(world, branch, right, world.spec.encounters - 1)
        if (changed[0] != changed[1]) != (area != "reed" and bool(i % 2)):
            raise ValueError("Invalid distinct-arm condition")
        values = world.pair(saved=record[mode])[1]
        all_three = before == steady == world.best and improved == changed
        rows.append(
            {
                "original": before == world.best,
                "maintained": steady == world.best,
                "adapted": improved == changed,
                "all_three": all_three,
                "chain": bool(values["joint"]),
                "chain_and_all_three": all_three and bool(values["joint"]),
            }
        )
    return (method, area, i), {k: 100 * fmean(r[k] for r in rows) for k in rows[0]}


def report(directory, jobs):
    tasks = product([directory], METHODS, REGIONS, range(COUNT))
    with ProcessPoolExecutor(jobs) as pool:
        data = dict(pool.map(audit, tasks))
    result = {}
    for name, places, indices in (
        ("all", REGIONS, range(COUNT)),
        ("exclusive", ("clay", "dune"), range(1, COUNT, 2)),
    ):
        part = {"pairs": len(places) * len(indices) * len(DYNAMIC)}
        for method in METHODS:
            cell = {}
            for what in next(iter(data.values())):
                rows = [[data[method, p, i][what] for i in indices] for p in places]
                center = fmean(fmean(r) for r in rows)
                se = sum(variance(r) / len(r) for r in rows) ** 0.5 / len(rows)
                cell[what] = {"hits": round(center * part["pairs"] / 100), "mean": center, "se": se}
            part[method] = cell
        result[name] = part
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--jobs", type=int, default=4, choices=range(1, 7))
    args = parser.parse_args()
    print(canonical(report(args.directory, args.jobs)).decode())
