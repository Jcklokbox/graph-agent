"""Rehearse a stratified *action* replay on a spent context sample. No new scores."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from hashlib import sha256
import gzip
import json
from pathlib import Path
from random import Random
from time import monotonic, process_time
from zipfile import ZipFile

from context import cross, run
from occasion.field import DYNAMIC, Field
from occasion.study import canonical


def choose(regimes, seed):
    """Cover single-mode areas and balance two matched two-mode areas with equal inclusion."""
    by_region = defaultdict(lambda: defaultdict(list))
    for k, (area, regime) in enumerate(regimes):
        by_region[area][regime].append(k)
    dual = [v for v in by_region.values() if len(v) == 2]
    if len(dual) != 2 or set(dual[0]) != set(dual[1]) or any(len(m) > 2 for m in by_region.values()):
        raise ValueError("This allocation requires exactly two matched two-mode regions")
    if any(len({len(x) for x in m.values()}) != 1 for m in dual):
        raise ValueError("Unequal strata: do not claim equal inclusion")
    if len({sum(map(len,m.values())) for m in by_region.values()}) != 1:
        raise ValueError("Unequal region sizes")
    rng = Random(seed)
    forced = sorted(dual[0])
    rng.shuffle(forced)
    return tuple(rng.choice(m[next(iter(m)) if len(m) == 1 else forced.pop()]) for m in by_region.values())


def classify():
    for area, j in cross.INPUTS:
        modes = set()
        for task in DYNAMIC:
            w = Field(area, cross.FIRST + j, task, namespace="crossing-transfer:1")
            modes.add("shared" if w.target == w.best[1 - w.affected] else "third")
        if len(modes) != 1:
            raise ValueError("Mode now depends on task; change the replay unit")
        yield area, modes.pop()


def check(args):
    i, name, data, repeat = args
    start = process_time()
    stored, tapes, cost = json.loads(gzip.decompress(data))
    if stored != [run.identify("cross")[1], i, name] or tapes[0] != name:
        raise ValueError("Wrong method, sample or source")
    _, scores, ticks = cross.play(i, saved=tapes)
    repriced = process_time()
    if repeat and canonical(cross.play(i, make=name)[0]) != canonical(tapes):
        raise ValueError(f"Different actions at {name}/{i}")
    return name, i, scores, ticks, cost, repriced - start, process_time() - repriced


def audit(archive, jobs, seed):
    started = datetime.now(UTC).isoformat()
    start = monotonic()
    if sha256(archive.read_bytes()).hexdigest() != "652e616c78862a7af5f2bd37e830f33b2923301d57787cb64811e26f23a59d2f":
        raise ValueError("Expected the archived study, not a local replacement")
    regimes = tuple(classify())
    sample = choose(regimes, seed)
    print("Selected before scoring:", sample, [regimes[i] for i in sample], flush=True)
    with ZipFile(archive) as z:
        prefix = "study/finaltransfer/"
        requests = [(i, n, z.read(f"{prefix}{i:04d}-{n}.gz"), i in sample)
                    for i in range(cross.COUNT) for n in cross.ROSTER]
        source = z.read(prefix + "report.json")
    with ProcessPoolExecutor(jobs) as pool:
        results = list(pool.map(check, requests))
    outcomes, costs, lengths = {}, [], {}
    for n, i, s, turns, cost, _, _ in results:
        outcomes[n, i] = s
        costs.append(cost)
        if lengths.setdefault(i, turns) != turns:
            raise ValueError("Cost mismatch")
    report = cross.tally(outcomes)
    report.update(source=run.identify("cross")[1], calendar_ticks=sum(lengths.values()),
                  turns=len(cross.ROSTER) * sum(lengths.values()), sessions=len(results),
                  worker_cpu=sum(t["cpu"] for t in costs), first=min(t["start"] for t in costs),
                  last=max(t["end"] for t in costs))
    if canonical(report) != source:
        raise ValueError("Report changed. Check interpreter version and source.")
    print(json.dumps(dict(start_utc=started, elapsed_s=monotonic()-start, end_utc=datetime.now(UTC).isoformat(),
          seed=seed, original={i:regimes[i] for i in cross.SAMPLE}, sample={i:regimes[i] for i in sample},
          reprice_actor_bundles=len(results), reprice_steps=report["turns"],
          action_actor_bundles=len(sample)*len(cross.ROSTER),
          action_steps=sum(lengths[i] for i in sample)*len(cross.ROSTER),
          reprice_cpu_s=sum(r[-2] for r in results), action_cpu_s=sum(r[-1] for r in results),
          unchanged_sha256=sha256(source).hexdigest()), sort_keys=True))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--jobs", type=int, default=4, choices=range(1, 7))
    cli.add_argument("--seed", type=str, required=True)
    audit(**vars(cli.parse_args()))
