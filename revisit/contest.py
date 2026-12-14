"""Frozen, two-stage challenge. A fast failure always stops old-agent runs.

Check reconstructs the full schedules and prices from seeds. Creation
additionally requires the optional package on PYTHONPATH, verified by
content rather than the presence of a directory with a particular name.
"""

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from revisit.contest_actors import FAST, PRODUCT, build, check_source
from revisit.contest_report import compare, display
from revisit.lives import SETS, TASKS, N, Season, play, tape
from revisit.scoring import pack, score
from revisit.track import OLD, PART, canonical, lock

COHORTS = {
    "ash": Season(168, (3, 6), 1, 3, 2, False),
    "salt": Season(216, (3, 7), 3, 4, 1, True),
    "loam": Season(264, (4, 7), 4, 2, 3, False),
}
FROZEN = "6f59e03b4f0ec947206092767cae4627dd25d83b2c62a18744b8006bf9d22616"


@cache
def signature():
    if lock() != FROZEN:
        raise ValueError("Original study content changed")
    h = sha256(canonical([PRODUCT, FROZEN]))
    for name in (
        "stack.py",
        "riskdev.py",
        "contest_actors.py",
        "contest_report.py",
        "contest.py",
        "COMPETITION.md",
    ):
        h.update(name.encode() + b"\0" + Path(__file__).with_name(name).read_bytes() + b"\0")
    return h.hexdigest()


def games(cohort, start):
    if cohort in SETS or cohort not in COHORTS or start not in range(0, N, PART):
        raise ValueError("Not a registered shard")
    # Use the original generator with a distinct name and schedule.
    # Remove this evaluator entry before even constructing an actor.
    SETS[cohort] = COHORTS[cohort]
    try:
        return {(cohort, i, f): tape(cohort, i, f) for i in range(start, start + PART) for f in TASKS}
    finally:
        del SETS[cohort]


def check(data, meta, creating=False):
    if not isinstance(data, dict):
        raise TypeError("Invalid record")
    contents = dict(data)
    if contents.pop("sha256") != sha256(canonical(contents)).hexdigest():
        raise ValueError("Ledger checksum failed")
    pairs = contents.pop("pairs")
    python = contents.pop("python")
    if (creating and python != sys.version.split()[0]) or contents != meta:
        raise ValueError("Ledger identity mismatch")
    if not isinstance(pairs, list) or len(pairs) != PART * len(TASKS):
        raise ValueError("Incomplete ledger")
    return pairs


def record(folder, key, cohort, start, cases, creating):
    meta = {"participant": key, "cohort": cohort, "start": start, "source": signature()}
    file = folder / f"{key}-{cohort}-{start:02d}.json"
    fresh = creating and not file.exists()
    if fresh:
        actor = build(key)
        pairs = [pack(play(g, actor, False) + play(g, actor, True)) for g in cases.values()]
    else:
        pairs = check(json.loads(file.read_bytes()), meta, creating)
    # Even a correct digest cannot make an impossible payment legal.
    table = {where: score(g, p) for (where, g), p in zip(cases.items(), pairs, strict=True)}
    if fresh:
        data = dict(meta, pairs=pairs, python=sys.version.split()[0])
        data["sha256"] = sha256(canonical(data)).hexdigest()
        temp = file.with_suffix(f".{os.getpid()}.tmp")
        temp.write_bytes(canonical(data) + b"\n")
        try:
            os.link(temp, file)
        finally:
            temp.unlink(missing_ok=True)
    return key, fresh, table


def worker(job):
    folder, names, cohort, start, creating = job
    cases = games(cohort, start)
    return [record(folder, k, cohort, start, cases, creating) for k in names]


def fill(folder, names, creating, jobs):
    data = {name: {} for name in names}
    # Stick to short resumable tasks for expensive agents. While only
    # checking, reconstruct the schedule once for every paired rival.
    groups = [(k,) for k in names] if creating and names == OLD else [names]
    items = [(folder, group, c, i, creating) for i in range(0, N, PART) for c in COHORTS for group in groups]
    started = perf_counter()
    written = 0
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for done, part in enumerate(pool.map(worker, items), 1):
            for key, fresh, rows in part:
                written += fresh
                data[key].update(rows)
            if creating and (done <= jobs or done % 6 == 0 or done == len(items)):
                print(
                    f"{done}/{len(items)} jobs, {written} new blocks, {perf_counter() - started:.1f}s",
                    file=sys.stderr,
                    flush=True,
                )
    return data


def campaign(folder, creating, complete, jobs):
    if creating:
        check_source()
        folder.mkdir(parents=True, exist_ok=True)
    table = fill(folder, FAST, creating, jobs)
    results = compare(table, COHORTS)
    if complete:
        if not results["clear_so_far"]:
            raise ValueError("A required fast test failed. Do not spend the old-prototype budget.")
        table.update(fill(folder, OLD, creating, jobs))
        results = compare(table, COHORTS)
    return dict(results, source=signature(), product=PRODUCT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--run", action="store_true", help="Create missing blocks; default only verifies the saved decisions"
    )
    parser.add_argument(
        "--full", action="store_true", help="Include prior prototypes, only if the notebook screen passes"
    )
    parser.add_argument("--jobs", type=int, default=1, choices=range(1, 9))
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    summary = campaign(args.folder, args.run, args.full, args.jobs)
    if args.json:
        print(canonical(summary).decode())
    else:
        display(summary)


if __name__ == "__main__":
    main()
