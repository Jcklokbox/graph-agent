"""Resume keyed receipts, count actual work, and refuse partial scorecards."""

import argparse
import gzip
import json
import os
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from functools import cache
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from time import process_time

from context import agent, table
from occasion.holdout import stamp
from occasion.study import canonical


@cache
def identify(study):
    panel = import_module("context." + study)
    inputs = [Path(__file__), Path(agent.__file__), Path(table.__file__), Path(panel.__file__)]
    inputs += list(getattr(panel, "EXTRA", ()))
    digests = [sha256(p.read_bytes()).hexdigest() for p in inputs]
    return panel, sha256(canonical([panel.PANEL, stamp(), digests])).hexdigest()


def now():
    return datetime.now(UTC).isoformat()


def work(args):
    study, mode, directory, i, name = args
    panel, key = identify(study)
    path = directory / f"{i:04d}-{name}.gz"
    tag = [key, i, name]
    if mode == "make" and not path.exists():
        start, t = now(), process_time()
        tapes, scores, turns = panel.play(i, make=panel.ROSTER[name])
        cost = {"start": start, "end": now(), "cpu": process_time() - t}
        tmp = path.with_suffix(f".{os.getpid()}.part")
        tmp.write_bytes(gzip.compress(canonical([tag, tapes, cost]), compresslevel=5, mtime=0))
        tmp.replace(path)
    else:
        stored, tapes, cost = json.loads(gzip.decompress(path.read_bytes()))
        if stored != tag:
            raise ValueError(f"Stale ticket: {path.name}")
        _, scores, turns = panel.play(i, saved=tapes)
        if mode == "repeat" or (mode == "sample" and i in panel.SAMPLE):
            actual = panel.play(i, make=panel.ROSTER[name])[0]
            if canonical(actual) != canonical(tapes):
                raise ValueError(f"Changed actions: {path.name}")
    return name, i, scores, turns, cost


def run(study, mode, directory, jobs, first=0, stop=None):
    panel, key = identify(study)
    if stop is None:
        stop = panel.COUNT
    if not 0 <= first < stop <= panel.COUNT:
        raise ValueError("Invalid slice")
    if mode == "make":
        directory.mkdir(exist_ok=True, parents=True)
    tasks = [(study, mode, directory, i, name) for i in range(first, stop) for name in panel.ROSTER]
    rows, times, ticks = {}, [], {}
    print(now(), mode, study, key, first, stop, len(tasks), flush=True)
    with ProcessPoolExecutor(jobs) as pool:
        for j, (name, i, scores, turns, cost) in enumerate(pool.map(work, tasks), 1):
            rows[name, i] = scores
            times.append(cost)
            if ticks.setdefault(i, turns) != turns:
                raise ValueError(f"Unequal ticks on calendar {i}")
            if j % (4 * len(panel.ROSTER)) == 0:
                print(now(), j, "/", len(tasks), flush=True)
    print(now(), "complete", len(ticks), "units")
    if first != 0 or stop != panel.COUNT:
        return
    report = panel.tally(rows)
    report.update(
        source=key,
        calendar_ticks=sum(ticks.values()),
        turns=len(panel.ROSTER) * sum(ticks.values()),
        sessions=len(tasks),
        worker_cpu=sum(t["cpu"] for t in times),
        first=min(t["start"] for t in times),
        last=max(t["end"] for t in times),
    )
    dest = directory / "report.json"
    payload = canonical(report)
    if not dest.exists() and mode in ("make", "verify"):
        dest.write_bytes(payload)
    elif payload != dest.read_bytes():
        raise ValueError("Report changed")
    print("Source digest", key, "report SHA256", sha256(payload).hexdigest())
    print(report["tests"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study", type=str)
    cli.add_argument("mode", choices=("make", "verify", "sample", "repeat"))
    cli.add_argument("directory", type=Path)
    cli.add_argument("--jobs", type=int, default=4, choices=range(1, 7))
    cli.add_argument("--first", type=int, default=0)
    cli.add_argument("--stop", type=int)
    run(**vars(cli.parse_args()))
