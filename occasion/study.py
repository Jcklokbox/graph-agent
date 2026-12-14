"""One independent bundle per region and index, never one sample per tick."""

import argparse
import gzip
import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import cache, partial
from hashlib import sha256
from itertools import product
from math import sqrt
from pathlib import Path
from statistics import fmean, variance
from time import monotonic

from graph_agent import revisit

from journey import controller, linked
from occasion.agent import OccasionAgent
from occasion.field import COUNT, DYNAMIC, REGIONS, STABLE, Field
from occasion.notebook import Prefix

RIVALS = {
    "linked": linked.LinkedAgent,
    "parent": revisit.RevisitAgent,
    "ordered": Prefix,
    "bag": partial(Prefix, unordered=True),
}
METHODS = {
    "occasion": OccasionAgent,
    **RIVALS,
    "no_mark": partial(OccasionAgent, marks=False),
    "no_control": partial(OccasionAgent, condition=False),
    "no_borrow": partial(OccasionAgent, borrow=False),
    "fixed": partial(OccasionAgent, focus=False),
    "no_age": partial(OccasionAgent, price=0, retention=1),
}
SIZE = 4


def canonical(item):
    return json.dumps(item, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


@cache
def fingerprint():
    root = Path(__file__).parent
    paths = [root / k for k in ("agent.py", "notebook.py", "field.py", "study.py", "PLAN.md")]
    paths.extend(Path(m.__file__) for m in (controller, linked, revisit))
    return sha256(canonical({p.name: sha256(p.read_bytes()).hexdigest() for p in paths})).hexdigest()


def execute(task):
    directory, mode, method, region, start = task
    begin = monotonic()
    path = directory / f"{method}-{region}-{start:02}.gz"
    header = [fingerprint(), method, region, start]
    create = mode == "make" and not path.exists()
    if create:
        tapes = []
    else:
        label, tapes = json.loads(gzip.decompress(path.read_bytes()))
        if header != label or len(tapes) != SIZE * len(DYNAMIC + STABLE):
            raise ValueError("Mismatched qualification")
    rows = []
    for i, scene in product(range(start, start + SIZE), DYNAMIC + STABLE):
        world = Field(region, i, scene)
        if create:
            tape, summary = world.pair(build=METHODS[method])
            tapes.append(tape)
        else:
            tape, summary = world.pair(saved=tapes[len(rows)])
            if mode == "repeat" or (mode == "sample" and i == 0):
                fresh, _ = world.pair(build=METHODS[method])
                if tape != fresh:
                    raise ValueError(f"Independent decision replay failed: {method} {region} {i} {scene}")
        rows.append((i, scene, summary))
    if create:
        temp = path.with_suffix(f".{os.getpid()}.tmp")
        temp.write_bytes(gzip.compress(canonical([header, tapes]), compresslevel=5, mtime=0))
        temp.replace(path)
    return method, region, rows, monotonic() - begin


def estimate(value):
    groups = {p: [value(p, i) for i in range(COUNT)] for p in REGIONS}
    middle = {p: fmean(v) for p, v in groups.items()}
    mu = fmean(middle.values())
    se = sqrt(sum(variance(v) / len(v) for v in groups.values())) / len(groups)
    return {
        "mean": mu,
        "groups": middle,
        "se": se,
        "range2": [mu - 2 * se, mu + 2 * se],
        "floor3": mu - 3 * se,
    }


def analyze(data):
    keys = set(product(REGIONS, range(COUNT), DYNAMIC + STABLE))
    if set(data) != set(METHODS) or any(set(v) != keys for v in data.values()):
        raise ValueError("Incomplete cohort")

    def levels(scene_set, method, other=None):
        fields = data[method][next(iter(REGIONS)), 0, scene_set[0]].keys() - {"turns"}

        def value(area, i, k):
            return fmean(
                data[method][area, i, s][k] - (data[other][area, i, s][k] if other else 0.0)
                for s in scene_set
            )

        return {k: estimate(partial(value, k=k)) for k in fields}

    groups = {"dynamic": DYNAMIC, "stable": STABLE, **{s: (s,) for s in DYNAMIC + STABLE}}
    results = {g: {k: levels(s, k) for k in METHODS} for g, s in groups.items()}
    changes = {
        g: {k: levels(s, "occasion", k) for k in METHODS if k != "occasion"} for g, s in groups.items()
    }
    new = results["dynamic"]["occasion"]
    tests = {}
    for k in RIVALS:
        x = changes["dynamic"][k]
        tests[f"earn:{k}"] = (
            x["earned"]["floor3"] > 0
            and min(x["earned"]["groups"].values()) > 0
            and x["expected"]["mean"] > 0
        )
        tests[f"keep:{k}"] = (
            min(x["stable"]["floor3"], x["stable_post"]["floor3"], changes["stable"][k]["earned"]["floor3"])
            > -1
        )
    tests["selective"] = (
        new["target_effect"]["floor3"] > 20
        and abs(new["side_effect"]["mean"]) + 3 * new["side_effect"]["se"] < 10
        and new["other_hold"]["floor3"] > 200 / 3
    )
    tests["earlier_mark"] = changes["dynamic"]["no_mark"]["earned"]["floor3"] > 0
    tests["ignore_lure"] = changes["lure"]["no_control"]["earned"]["floor3"] > 0
    turns = sum(row["turns"] for row in data["occasion"].values())
    if any(sum(r["turns"] for r in rows.values()) != turns for rows in data.values()):
        raise ValueError("Different costs")
    return {
        "frozen": fingerprint(),
        "turns": turns,
        "total": turns * len(data),
        "scores": results,
        "difference": changes,
        "tests": tests,
        "pass": all(tests.values()),
    }


def run(directory, mode, jobs):
    if mode == "make":
        directory.mkdir(parents=True, exist_ok=True)
    clock = monotonic()
    costs = {a: 0.0 for a in METHODS}
    data = {a: {} for a in METHODS}
    tasks = list(product([directory], [mode], REGIONS, range(0, COUNT, SIZE), METHODS))
    tasks = [(d, m, h, r, i) for d, m, r, i, h in tasks]
    with ProcessPoolExecutor(jobs) as pool:
        for j, (method, region, rows, elapsed) in enumerate(pool.map(execute, tasks), 1):
            for i, s, row in rows:
                data[method][region, i, s] = row
            costs[method] += elapsed
            if j % len(METHODS) == 0:
                print(f"{j}/{len(tasks)} completed in {monotonic() - clock:.2f} s", flush=True)
    report = analyze(data)
    summary = directory / "summary.json"
    payload = canonical(report)
    if mode == "make" and not summary.exists():
        summary.write_bytes(payload)
    elif summary.read_bytes() != payload:
        raise ValueError("Summary mismatch")
    print(f"Source {fingerprint()} report {sha256(payload).hexdigest()}")
    print("Worker seconds", {k: round(v, 2) for k, v in costs.items()})
    print("Unmet conditions:", [k for k, v in report["tests"].items() if not v])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("make", "verify", "sample", "repeat"))
    p.add_argument("folder", type=Path)
    p.add_argument("--jobs", type=int, choices=range(1, 7), default=4)
    args = p.parse_args()
    run(args.folder, args.mode, args.jobs)
