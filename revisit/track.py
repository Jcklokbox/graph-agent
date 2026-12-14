"""Generate or check deterministic blocks without importing a checkpoint as executable state."""

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import cache, lru_cache, partial
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from development.research.revisit_agent import RevisitAgent
from field_panel.controls import Discount, TwoStep
from revisit.lives import SETS, TASKS, N, play, tape
from revisit.notebooks import Focused, Means, Pick, RecallPad, Regular, SplitBook, Transitions
from revisit.scoring import pack, score

ROOT = Path(__file__).resolve().parents[1]
PART = 4
OLD = ("renew", "outcome", "effect")
BOOKS = {
    "regular": partial(Regular, period=36, window=8),
    "discount": Discount,
    "two": TwoStep,
    "decay": partial(Means, decay=0.985),
    "bonus": partial(Means, decay=0.95, bonus=0.04),
    "focused": Focused,
    "pick": Pick,
    "keys": partial(SplitBook, all_keys=True, shared=True),
    "split": SplitBook,
    "register": RecallPad,
    "transitions": Transitions,
    "views": partial(RevisitAgent, 3, paths=False, effects=False, recall=False),
}
TESTS = {
    "no-clock": {"price": 0, "retention": 1},
    "no-bonus": {"price": 0},
    "fixed-history": {"renew_history": False},
    "no-plan": {"plan": False},
    "no-cue": {"recall": False},
    "no-pooling": {"pooling": False},
    "no-motion": {"paths": False},
}
RIVALS = (*OLD, *BOOKS)
ACTORS = (*RIVALS, "revisit", *TESTS)


@cache
def factory(key):
    if key in OLD:
        src = ROOT / "development"
        sys.path.insert(0, str(src))
        from research.effect_agent import EffectAgent
        from research.outcome_agent import OutcomeAgent
        from research.renew_agent import RenewAgent

        cls = dict(zip(OLD, (RenewAgent, OutcomeAgent, EffectAgent), strict=True))[key]
        for name, module in tuple(sys.modules.items()):
            if name.startswith("research.") and not Path(module.__file__).resolve().is_relative_to(
                src / "research"
            ):
                raise ImportError("Not a local research policy")
        return partial(cls, 3)
    if key in BOOKS:
        return BOOKS[key]
    return partial(RevisitAgent, 3, **({} if key == "revisit" else TESTS[key]))


@lru_cache(maxsize=1)
def lock():
    h = sha256()
    files = list((ROOT / "development" / "research").glob("*.py"))
    files.extend(
        ROOT / "revisit" / f
        for f in (
            "lives.py",
            "track.py",
            "scoring.py",
            "pilot.py",
            "notebooks.py",
            "report.py",
            "__main__.py",
            "PROTOCOL.md",
        )
    )
    files.append(ROOT / "field_panel" / "controls.py")
    for path in sorted(files):
        h.update(path.relative_to(ROOT).as_posix().encode() + b"\x00" + path.read_bytes() + b"\x00")
    return h.hexdigest()


def canonical(record):
    return json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def block(path, key, cohort, start, *, create=False):
    """Shard identity is checked before resume. Hashes catch accidents, not tampering."""
    file = path / f"{key}-{cohort}-{start:02}.json"
    expected = {"agent": key, "set": cohort, "offset": start, "source": lock()}
    python = sys.version.split()[0]
    fresh = not file.exists()
    if fresh:
        if not create:
            raise FileNotFoundError(file)
        build = factory(key)
        packed = []
    else:
        saved = json.loads(file.read_bytes())
        if saved.pop("sha256") != sha256(canonical(saved)).hexdigest():
            raise ValueError(f"{file}: checksum")
        packed = saved.pop("pairs")
        runtime = saved.pop("python")
        if saved != expected or (create and runtime != python) or len(packed) != PART * len(TASKS):
            raise ValueError(f"{file}: incompatible block")
    stats = {}
    for i in range(start, start + PART):
        for family in TASKS:
            game = tape(cohort, i, family)
            if fresh:
                packed.append(pack(play(game, build, False) + play(game, build, True)))
            stats[i, family] = score(game, packed[len(stats)])
    if fresh:
        data = dict(expected, python=python, pairs=packed)
        data["sha256"] = sha256(canonical(data)).hexdigest()
        temp = file.with_suffix(f".{os.getpid()}.tmp")
        temp.write_bytes(canonical(data) + b"\n")
        # A concurrent writer cannot silently replace a completed block.
        try:
            os.link(temp, file)
        finally:
            temp.unlink(missing_ok=True)
    return fresh, stats


def worker(job):
    start = perf_counter()
    fresh, _ = block(*job, create=True)
    return fresh, perf_counter() - start


def run(folder, actors, sets, workers, limit):
    if not 1 <= workers <= 32 or not 1 <= limit <= N // PART:
        raise ValueError("Invalid worker count or number of blocks")
    if len(set(actors)) != len(actors) or len(set(sets)) != len(sets):
        raise ValueError("Duplicate jobs")
    folder.mkdir(parents=True, exist_ok=True)
    # Round-robin across costly previous actors, then quick notebooks and ablations.
    jobs = [
        (folder, k, s, j * PART)
        for group in (OLD, tuple(k for k in actors if k not in OLD))
        for s in sets
        for j in range(limit)
        for k in group
        if k in actors
    ]
    t0 = perf_counter()
    count = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (job, (fresh, seconds)) in enumerate(zip(jobs, pool.map(worker, jobs), strict=True), start=1):
            count += fresh
            if i <= workers or i % 12 == 0 or i == len(jobs):
                print(
                    f"{i}/{len(jobs)} blocks ({count} new) {job[1:]!s} {seconds:.2f}s; elapsed {perf_counter() - t0:.1f}s",
                    flush=True,
                )


def checked(folder, key):
    rows = {}
    for cohort in SETS:
        for start in range(0, N, PART):
            _, part = block(folder, key, cohort, start)
            rows.update({(cohort, i, family): r for (i, family), r in part.items()})
    return rows
