"""Do learned marks and road credit still work in one controller?

Use the original three evaluators with fresh seeds. One method-name
dispatch, in the evaluator only: books is a relay of three strong
notebooks told which panel it is going to face.
"""

import argparse
import gzip
import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import cache, partial
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random
from statistics import fmean
from time import monotonic

from graph_agent.revisit import RevisitAgent, _ties, _Views

from journey import roads, town
from journey.linked import LinkedAgent
from occasion import crossing
from occasion.agent import OccasionAgent
from occasion.field import COUNT, DYNAMIC, REGIONS, Field
from occasion.notebook import Prefix
from occasion.study import canonical, estimate, fingerprint
from revisit import lives, scoring, stack
from revisit.lives import Season

GROUPS = {"original": lives.TASKS, **town.GROUPS, "lamp": DYNAMIC}
METRICS = ("earned", "expected", "stable", "post_stable", "post_changed")
METHODS = {
    "crossing": crossing.CrossingAgent,
    "linked": LinkedAgent,
    "occasion": OccasionAgent,
    "parent": RevisitAgent,
    "books": None,
}
SCHEDULE = {
    "reed": ("mint", "west", Season(168, (3, 6), 1, 3, 2, False)),
    "clay": ("silt", "south", Season(216, (3, 7), 3, 4, 1, True)),
    "dune": ("linen", "north", Season(264, (4, 7), 4, 2, 3, False)),
}


class Projections:
    """The direct sensor-only notebook used in the previous street comparison."""

    def __init__(self, d, n, v, seed):
        self.v = v
        self.rng = Random(seed)
        self.views = _Views(d - 1, n)

    def step(self, x):
        q, b, _ = self.views.read(x[: self.v] + x[self.v + 1 :], 0.04)
        choices = _ties(tuple(u + v for u, v in zip(q, b, strict=True)))
        self.a = choices[0] if len(choices) == 1 else self.rng.choice(choices)
        return self.a

    def learn(self, y):
        self.views.learn(self.a, y[self.v], 0.95)


@cache
def stamp():
    here = Path(__file__).parent
    sources = [Path(m.__file__) for m in (roads, town, crossing, lives, scoring, stack)]
    sources.extend(Path(stack.__file__).with_name(f) for f in ("notebooks.py", "pilot.py"))
    sources.extend([Path(__file__), here / "RELAY.md"])
    hashes = {f.name: sha256(f.read_bytes()).hexdigest() for f in sources}
    return sha256(canonical([fingerprint(), hashes])).hexdigest()


def bundles(area, i, who, saved=None):
    make = METHODS[who]
    name, place, season = SCHEDULE[area]
    records = {}
    result = {}
    if name in lives.SETS:
        raise ValueError("Seed reuse")
    lives.SETS[name] = season
    try:
        originals = {s: lives.tape(name, i, s) for s in lives.TASKS}
    finally:
        del lives.SETS[name]
    take = partial(make, 4, 2, 3) if make else stack.Stack
    for s, world in originals.items():
        if saved is None:
            pair = scoring.pack(lives.play(world, take, False) + lives.play(world, take, True))
        else:
            pair = saved[s]
        row = scoring.score(world, pair)
        row["stable"] = row["steady"]
        row["post_stable"] = row["post_steady"]
        records[s] = pair
        result[s] = row
    if saved is None:
        tickets, summary = town.exercise(place, 12000 + i, make=make or Projections)
    else:
        tickets, summary = town.exercise(place, 12000 + i, saved=saved["town"])
    records["town"] = tickets
    result.update(summary)
    turns = season.length * 2 * len(lives.TASKS) + town.REGIONS[place].horizon * 16
    for s in DYNAMIC:
        world = Field(area, i, s, namespace="crossing-transfer:1")
        if saved is None:
            rec, row = world.pair(build=make or Prefix)
        else:
            rec, row = world.pair(saved=saved[s])
        row["post_stable"] = row["stable_post"]
        row["post_changed"] = row["improved_post"]
        result[s] = row
        records[s] = rec
        turns += row["turns"]
    if saved is not None and records != saved:
        raise ValueError("Unexpected receipt")
    if len(result) != sum(map(len, GROUPS.values())):
        raise ValueError("Missing task or duplicate name")
    return records, result, turns


def one(task):
    directory, mode, area, i, who = task
    path = directory / f"{who}-{area}-{i:02}.gz"
    key = [stamp(), area, i, who]
    start = monotonic()
    if mode == "make" and not path.exists():
        rec, rows, ticks = bundles(area, i, who)
        temp = path.with_suffix(f".{os.getpid()}.tmp")
        temp.write_bytes(gzip.compress(canonical([key, rec]), compresslevel=5, mtime=0))
        temp.replace(path)
    else:
        tag, rec = json.loads(gzip.decompress(path.read_bytes()))
        if key != tag:
            raise ValueError("Wrong evaluation identity")
        _, rows, ticks = bundles(area, i, who, rec)
        if mode == "repeat" or (mode == "sample" and i == 0):
            if bundles(area, i, who)[0] != rec:
                raise ValueError(f"Different decisions: {who} {area} {i}")
    return area, i, who, rows, ticks, monotonic() - start


def tally(data):
    if set(data) != set(product(REGIONS, range(COUNT), METHODS)):
        raise ValueError("Incomplete panel")

    def values(group, who, field):
        def get(p, i):
            series = data[p, i, who]

            def avg(keys):
                return fmean(series[s][field] for s in keys)

            if group == "all":
                town_mean = fmean(avg(cases) for cases in town.GROUPS.values())
                return fmean((avg(lives.TASKS), town_mean, avg(DYNAMIC)))
            if group in GROUPS:
                return avg(GROUPS[group])
            return series[group][field]

        return get

    levels = {}
    differences = {}
    for group in ("all", *GROUPS):
        fields = METRICS
        if group == "lamp":
            fields += ("target_effect", "side_effect", "joint", "delay", "other_hold")
        levels[group] = {who: {k: estimate(values(group, who, k)) for k in fields} for who in METHODS}

        def delta(rival, k):
            actual = values(group, "crossing", k)
            old = values(group, rival, k)
            return estimate(lambda p, i: actual(p, i) - old(p, i))

        differences[group] = {who: {k: delta(who, k) for k in fields} for who in METHODS if who != "crossing"}
    detail = {
        s: {who: estimate(values(s, who, "earned")) for who in METHODS}
        for family in GROUPS.values()
        for s in family
    }
    tests = {}
    for rival, x in differences["all"].items():
        tests["gain:" + rival] = (
            x["earned"]["floor3"] > 0
            and min(x["earned"]["groups"].values()) > 0
            and min(x["expected"]["mean"], x["post_changed"]["mean"]) > 0
            and min(x["stable"]["floor3"], x["post_stable"]["floor3"]) > -1
        )
    for group, who in (
        ("original", "parent"),
        ("cash", "linked"),
        ("travel", "linked"),
        ("interleaved", "linked"),
        ("lamp", "occasion"),
    ):
        x = differences[group][who]
        tests["preserve:" + group] = x["earned"]["floor3"] > -1 and min(x[k]["mean"] for k in METRICS) > -1
    x = levels["lamp"]["crossing"]
    tests["recall"] = (
        x["target_effect"]["floor3"] > 20
        and abs(x["side_effect"]["mean"]) + 3 * x["side_effect"]["se"] < 10
        and x["other_hold"]["floor3"] > 200 / 3
    )
    responsive = {
        name: {k: estimate(values(name, "crossing", k)) for k in ("road", "shop")}
        for name in town.INTERLEAVED
    }
    for main, side in (("road", "shop"), ("shop", "road")):
        row = responsive[main]
        tests["independent:" + main] = row[main]["floor3"] > max(map(abs, row[side]["range2"]))
    return dict(
        scores=levels,
        difference=differences,
        cases=detail,
        response=responsive,
        tests=tests,
        passed=all(tests.values()),
    )


def run(directory, mode, jobs):
    if mode == "make":
        directory.mkdir(parents=True, exist_ok=True)
    counts = {name: 0 for name in METHODS}
    elapsed = {name: 0.0 for name in METHODS}
    first = monotonic()
    data = {}
    tasks = list(product([directory], [mode], REGIONS, range(COUNT), METHODS))
    with ProcessPoolExecutor(jobs) as pool:
        for n, (area, i, h, x, ticks, dt) in enumerate(pool.map(one, tasks), 1):
            data[area, i, h] = x
            counts[h] += ticks
            elapsed[h] += dt
            if n % 25 == 0:
                print(f"{n}/{len(tasks)} jobs in {monotonic() - first:.2f} s", flush=True)
    if len(set(counts.values())) != 1:
        raise ValueError("Different total costs")
    book = tally(data)
    book.update(stamp=stamp(), counts=counts, total=sum(counts.values()))
    report = directory / "summary.json"
    payload = canonical(book)
    if mode == "make" and not report.exists():
        report.write_bytes(payload)
    elif report.read_bytes() != payload:
        raise ValueError("Summary not identical")
    print("Worker seconds", {h: round(t, 2) for h, t in elapsed.items()})
    print("Source", stamp(), "report", sha256(payload).hexdigest())
    print("Unmet conditions:", [k for k, v in book["tests"].items() if not v])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("make", "verify", "sample", "repeat"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--jobs", type=int, default=4, choices=range(1, 7))
    args = parser.parse_args()
    run(args.directory, args.mode, args.jobs)
