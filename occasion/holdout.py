"""A fresh transfer after an explicit failure. Never reopen indices 0..19 for scoring.

Reuse the frozen transfer test as written: its candidate slot is named
'crossing'. Only the evaluator adapter uses that name. All files, output and
hashes identify the submitted agent and the previous failure separately.
"""

import argparse
import gzip
import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from hashlib import sha256
from itertools import product
from pathlib import Path
from statistics import fmean
from time import monotonic

from journey import town
from occasion import relay, supported
from occasion.study import canonical, estimate
from revisit import lives

ROSTER = {**relay.METHODS, "supported": supported.SupportedAgent}
FIRST = 20
COUNT = relay.COUNT


@cache
def stamp():
    paths = [Path(supported.__file__), Path(__file__), Path(__file__).with_name("HOLDOUT.md")]
    values = {p.name: sha256(p.read_bytes()).hexdigest() for p in paths}
    return sha256(canonical([relay.stamp(), FIRST, COUNT, values])).hexdigest()


def play(area, i, method, saved=None):
    if method not in ROSTER or not FIRST <= i < FIRST + COUNT:
        raise ValueError("Not a registered input")
    if method != "supported":
        return relay.bundles(area, i, method, saved)
    # Only the worker generating this one bundle sees the extra constructor.
    # This process is single-threaded. The original scorer is never altered.
    if "supported" in relay.METHODS:
        raise RuntimeError("Leaked admission")
    relay.METHODS["supported"] = supported.SupportedAgent
    try:
        return relay.bundles(area, i, method, saved)
    finally:
        del relay.METHODS["supported"]


def one(task):
    directory, mode, p, j, name = task
    i = FIRST + j
    path = directory / f"{name}-{p}-{i:02}.gz"
    tag = [stamp(), name, p, i]
    start = monotonic()
    if mode == "make" and not path.exists():
        tape, data, ticks = play(p, i, name)
        tmp = path.with_suffix(f".{os.getpid()}.part")
        tmp.write_bytes(gzip.compress(canonical([tag, tape]), compresslevel=5, mtime=0))
        tmp.replace(path)
    else:
        header, tape = json.loads(gzip.decompress(path.read_bytes()))
        if header != tag:
            raise ValueError("Wrong qualification")
        _, data, ticks = play(p, i, name, tape)
        if mode == "repeat" or (mode == "sample" and j == 0):
            if tape != play(p, i, name)[0]:
                raise ValueError(f"Changed decisions: {p} {i} {name}")
    return p, j, name, data, ticks, monotonic() - start


def repeat_protocol(data):
    if set(data) != set(product(relay.REGIONS, range(COUNT), ROSTER)):
        raise ValueError("Incomplete fresh test")
    candidate = {
        (p, j, "crossing" if name == "supported" else name): v
        for (p, j, name), v in data.items()
        if name != "crossing"
    }
    original = relay.tally(candidate)
    # The old contestant is kept *out* of the candidate slot. The four
    # original competitors and the exact same twelve checks are reused.
    for label in ("scores", "cases"):
        for levels in original[label].values():
            levels["supported"] = levels.pop("crossing")

    def compare(group, field, old=False):
        def read(p, j):
            def avg(h, scenes):
                return fmean(data[p, j, h][s][field] for s in scenes)

            def score(h):
                if group != "all":
                    return avg(h, relay.GROUPS[group])
                street = fmean(avg(h, scene) for scene in town.GROUPS.values())
                return fmean((avg(h, lives.TASKS), street, avg(h, relay.DYNAMIC)))

            previous = score("crossing")
            return previous if old else score("supported") - previous

        return estimate(read)

    for group in ("all", *relay.GROUPS):
        fields = tuple(original["scores"][group]["supported"])
        original["scores"][group]["crossing"] = {k: compare(group, k, True) for k in fields}
        original["difference"][group]["crossing"] = {k: compare(group, k) for k in fields}
    for s, levels in original["cases"].items():
        levels["crossing"] = estimate(lambda p, j: data[p, j, "crossing"][s]["earned"])
    extra = original["difference"]["all"]["crossing"]
    original["tests"]["repair"] = extra["earned"]["floor3"] > -0.25 and extra["post_changed"]["mean"] > 0
    original["passed"] = all(original["tests"].values())
    return original


def run(directory, mode, jobs):
    if mode == "make":
        directory.mkdir(exist_ok=True, parents=True)
    tasks = list(product([directory], [mode], relay.REGIONS, range(COUNT), ROSTER))
    data = {}
    costs = {name: 0 for name in ROSTER}
    times = {name: 0.0 for name in ROSTER}
    start = monotonic()
    with ProcessPoolExecutor(jobs) as pool:
        for n, (p, j, h, rows, ticks, t) in enumerate(pool.map(one, tasks), 1):
            data[p, j, h] = rows
            costs[h] += ticks
            times[h] += t
            if n % 30 == 0:
                print(f"{n}/{len(tasks)} in {monotonic() - start:.2f} s", flush=True)
    if len(set(costs.values())) != 1:
        raise ValueError("Unequal prices")
    result = repeat_protocol(data)
    result.update(stamp=stamp(), counts=costs, total=sum(costs.values()))
    dest = directory / "summary.json"
    payload = canonical(result)
    if mode == "make" and not dest.exists():
        dest.write_bytes(payload)
    elif payload != dest.read_bytes():
        raise ValueError("Report changed")
    print("Worker seconds", {k: round(t, 2) for k, t in times.items()})
    print("Source", stamp(), "report", sha256(payload).hexdigest())
    print("Unmet conditions:", [k for k, v in result["tests"].items() if not v])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("make", "verify", "sample", "repeat"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--jobs", type=int, default=4, choices=range(1, 7))
    args = parser.parse_args()
    run(args.directory, args.mode, args.jobs)
