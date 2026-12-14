"""Independent check of a single controller across and within jobs. See LINK.md."""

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

from graph_agent.revisit import _ties, _Views

from journey.linked import LinkedAgent, _RouteCredit
from journey.rivals import FACTORY
from journey.score import estimate
from journey.study import canonical, fingerprint
from journey.town import COUNT, GROUPS, INTERLEAVED, REGIONS, exercise

FIELDS = ("earned", "stable", "expected", "post_stable", "post_changed")


class Project:
    """Direct sensor projection; optionally add the route, but no earlier cue or site models."""

    def __init__(self, d, n, v, seed, *, thin=False):
        self.d, self.v = d, v
        self.rng = Random(seed)
        self.rows = _Views(d - 1, n)
        self.graph = _RouteCredit(d, n, v, seed) if thin else None

    def step(self, x):
        frame = x[: self.v] + x[self.v + 1 :]
        q, b, _ = self.rows.read(frame, 0.04)
        choices = _ties(tuple(u + v for u, v in zip(q, b, strict=True)))
        self.a = choices[0] if len(choices) == 1 else self.rng.choice(choices)
        if self.graph:
            advice = self.graph.recommend(frame)
            if advice is not None:
                self.a = advice.action
            self.graph.accept(frame, self.a)
        return self.a

    def learn(self, y):
        self.rows.learn(self.a, y[self.v], 0.95)
        if self.graph:
            self.graph.learn(y)


BASES = {k: FACTORY[k] for k in ("parent", "route", "excess", "first", "lags")}
BASES["views"] = Project
POLICIES = {"linked": LinkedAgent, **BASES, "thin": partial(Project, thin=True)}
BATCH = 4


@cache
def stamp():
    files = ("LINK.md", "linked.py", "town.py", "mix.py")
    hashes = {n: sha256((Path(__file__).parent / n).read_bytes()).hexdigest() for n in files}
    return sha256(canonical([fingerprint(), hashes])).hexdigest()


def batch(task):
    folder, mode, name, region, i = task
    start = monotonic()
    path = folder / f"{name}.{region}.{i:02}.gz"
    key = [stamp(), name, region, i]
    create = mode == "make" and not path.exists()
    if create:
        tapes = []
    else:
        saved, tapes = json.loads(gzip.decompress(path.read_bytes()))
        if key != saved or len(tapes) != BATCH:
            raise ValueError("Mismatched job")
    rows = []
    for j in range(i, i + BATCH):
        if create:
            track, detail = exercise(region, j, make=POLICIES[name])
            tapes.append(track)
        else:
            track, detail = exercise(region, j, saved=tapes[j - i])
            if mode == "repeat" or (mode == "sample" and j == 0):
                replay, _ = exercise(region, j, make=POLICIES[name])
                if track != replay:
                    raise ValueError("Mismatched actions in independent run")
        rows.append((name, region, j, detail))
    if create:
        tmp = path.with_suffix(f".{os.getpid()}.part")
        tmp.write_bytes(gzip.compress(canonical([key, tapes]), compresslevel=5, mtime=0))
        tmp.replace(path)
    return rows, monotonic() - start


def measure(data, who, field, scenes, other=None):
    def unit(p, i):
        a = data[who, p, i]
        b = data[other, p, i] if other else None
        return fmean(a[s][field] - (b[s][field] if b else 0) for s in scenes)

    return estimate({p: [unit(p, i) for i in range(COUNT)] for p in REGIONS})


def analyze(data):
    if set(data) != set(product(POLICIES, REGIONS, range(COUNT))):
        raise ValueError("Not all lives completed")
    every = tuple(s for g in GROUPS.values() for s in g)
    groups = {"all": every, **GROUPS}
    levels = {
        grp: {a: {m: measure(data, a, m, names) for m in FIELDS} for a in POLICIES}
        for grp, names in groups.items()
    }
    delta = {
        grp: {
            a: {m: measure(data, "linked", m, names, a) for m in FIELDS}
            for a in POLICIES
            if a != "linked"
        }
        for grp, names in groups.items()
    }
    per_task = {s: {a: measure(data, a, "earned", (s,))["mean"] for a in POLICIES} for s in every}
    response = {
        a: {s: {k: measure(data, a, k, (s,)) for k in ("road", "shop")} for s in INTERLEAVED}
        for a in POLICIES
    }
    tests = {}
    for a in BASES:
        x = delta["all"][a]
        tests["total:" + a] = (
            x["earned"]["floor3"] > 0
            and min(x["earned"]["groups"].values()) > 0
            and min(x["post_changed"]["mean"], x["expected"]["mean"]) > 0
            and min(x["stable"]["floor3"], x["post_stable"]["floor3"]) > -1
        )
    for grp, a in (
        ("cash", "parent"),
        ("travel", "route"),
        ("interleaved", "parent"),
        ("interleaved", "route"),
    ):
        tests["retain:" + grp + ":" + a] = delta[grp][a]["earned"]["floor3"] > -1
    for s, other in (("shop", "road"), ("road", "shop")):
        q = response["linked"][s]
        tests["independent:" + s] = q[s]["floor3"] > max(abs(x) for x in q[other]["range2"])
    turns = COUNT * sum(t.horizon for t in REGIONS.values()) * 16
    return {
        "frozen": stamp(),
        "bundles": len(REGIONS) * COUNT,
        "turns_per_policy": turns,
        "turns_total": turns * len(POLICIES),
        "tests": tests,
        "pass": all(tests.values()),
        "levels": levels,
        "change": delta,
        "cases": per_task,
        "response": response,
    }


def run(folder, mode, jobs):
    if mode == "make":
        folder.mkdir(parents=True, exist_ok=True)
    data = {}
    seconds = {a: 0.0 for a in POLICIES}
    tasks = list(product([folder], [mode], POLICIES, REGIONS, range(0, COUNT, BATCH)))
    start = monotonic()
    with ProcessPoolExecutor(max_workers=jobs) as workers:
        for j, (rows, elapsed) in enumerate(workers.map(batch, tasks), 1):
            for a, p, i, values in rows:
                data[a, p, i] = values
            seconds[rows[0][0]] += elapsed
            if j % 24 == 0:
                print(f"{j}/{len(tasks)} blocks in {monotonic() - start:.1f}s", flush=True)
    scores = analyze(data)
    path = folder / "summary.json"
    output = canonical(scores)
    if mode == "make" and not path.exists():
        path.write_bytes(output)
    elif path.read_bytes() != output:
        raise ValueError("Summary does not reproduce")
    print(f"Source {stamp()}, report {sha256(output).hexdigest()}")
    print("Worker seconds:", {k: round(v, 2) for k, v in seconds.items()})
    print("Conditions not met:", [k for k, v in scores["tests"].items() if not v])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("make", "verify", "sample", "repeat"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--jobs", type=int, choices=range(1, 7), default=4)
    args = parser.parse_args()
    run(args.directory, args.mode, args.jobs)
