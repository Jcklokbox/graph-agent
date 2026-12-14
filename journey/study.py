"""Run, validate or independently replay the paid-route study."""

import argparse
import gzip
import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from hashlib import sha256
from itertools import product
from pathlib import Path
from time import monotonic

from graph_agent import revisit

from journey.rivals import FACTORY
from journey.roads import EXCURSIONS, GUARDS, ROADS, District, Terrain

PLACES = {
    "switch": Terrain(2, 352, (3, 6), (0, 4), (0, 3), 1, False),
    "junction": Terrain(3, 488, (3, 6), (1, 4), (0, 3), 3, True),
    "depot": Terrain(4, 640, (4, 7), (0, 3), (1, 4), 2, False),
}
COUNT = 48
GROUP = 8
CELLS = EXCURSIONS + ROADS + GUARDS + ("free",)
HERE = Path(__file__).resolve().parent


def canonical(row):
    return json.dumps(row, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


@cache
def fingerprint():
    # This catches accidental source drift; hashes do not establish blinding.
    files = [
        HERE / f for f in ("PLAN.md", "controller.py", "rivals.py", "roads.py", "study.py", "score.py")
    ]
    files.append(Path(revisit.__file__))
    return sha256(canonical({p.name: sha256(p.read_bytes()).hexdigest() for p in files})).hexdigest()


def case(place, i, label):
    s = "toll" if label == "free" else label
    return District("paid-road-v1:" + place, PLACES[place], i, s, free=label == "free")


def key(actor, place, offset):
    return f"{actor}.{place}.{offset:02}.json.gz"


def execute(task):
    directory, mode, actor, place, offset = task
    start = monotonic()
    path = directory / key(actor, place, offset)
    meta = [fingerprint(), actor, place, offset]
    write = mode == "make" and not path.exists()
    if write:
        traces = []
    else:
        doc = json.loads(gzip.decompress(path.read_bytes()))
        if doc["meta"] != meta or len(doc["traces"]) != GROUP * len(CELLS):
            raise ValueError(f"Unexpected study or number of rows in {path.name}")
        traces = doc["traces"]
    stats = []
    for i, label in product(range(offset, offset + GROUP), CELLS):
        game = case(place, i, label)
        if write:
            tape, metrics = game.pair(make=FACTORY[actor])
            traces.append(tape)
        else:
            tape, metrics = game.pair(trace=traces[len(stats)])
            if mode == "repeat" or (mode == "sample" and i == 0):
                checked, _ = game.pair(make=FACTORY[actor])
                if checked != tape:
                    raise ValueError(f"Independent choice replay failed: {actor} {place} {i} {label}")
        stats.append((actor, place, i, label, metrics))
    if write:
        encoded = gzip.compress(canonical({"meta": meta, "traces": traces}), compresslevel=5, mtime=0)
        temp = path.with_suffix(f".{os.getpid()}.tmp")
        temp.write_bytes(encoded)
        temp.replace(path)
    return stats, monotonic() - start


def run(directory, mode, jobs):
    from journey.score import analyze

    if mode == "make":
        directory.mkdir(parents=True, exist_ok=True)
    data = {a: {} for a in FACTORY}
    cost = {a: 0.0 for a in FACTORY}
    tasks = list(product([directory], [mode], FACTORY, PLACES, range(0, COUNT, GROUP)))
    start = monotonic()
    with ProcessPoolExecutor(max_workers=jobs) as workers:
        for j, (rows, seconds) in enumerate(workers.map(execute, tasks), 1):
            for a, p, i, label, record in rows:
                data[a][p, i, label] = record
            cost[rows[0][0]] += seconds
            if j % (len(PLACES) * COUNT // GROUP) == 0:
                print(f"{j}/{len(tasks)} blocks; {monotonic() - start:.1f}s elapsed", flush=True)
    summary = analyze(data)
    result = directory / "summary.json"
    out = canonical(summary)
    if mode == "make" and not result.exists():
        result.write_bytes(out)
    elif result.read_bytes() != out:
        raise ValueError("Published summary does not match the receipts")
    print(f"Source {fingerprint()}, report {sha256(out).hexdigest()}")
    print("Seconds per policy summed across workers", {k: round(v, 2) for k, v in cost.items()})
    print(json.dumps(summary["tests"], indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("make", "verify", "sample", "repeat"))
    p.add_argument("directory", type=Path)
    p.add_argument("--jobs", type=int, default=4, choices=range(1, 7))
    args = p.parse_args()
    run(args.directory, args.mode, args.jobs)


if __name__ == "__main__":
    main()
