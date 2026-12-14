"""Small, paired engineering checks. Nothing here qualifies a policy."""

import cProfile
import gzip
import json
import os
import pstats
import sys
import time
from hashlib import sha256
from importlib import import_module, metadata
from pathlib import Path
from statistics import mean

from field_panel import watch
from field_panel.report import FIRST, FREEZE, Trace, check_lock, files_for
from field_panel.run import ACTORS, ROOT, factory
from field_panel.worlds import BUNDLES, FAIR, HORIZON, Tape, play

DEV = "lab-development-v1"
TABLES = ("discount", "two")
ARCHIVE = "633617ab9150345d53d6bf96eaba6174bbfd184edf6972f57541beb364a2d565"


def archive():
    check_lock()
    raw = (FIRST / "records.json.gz").read_bytes()
    if sha256(raw).hexdigest() != ARCHIVE:
        raise ValueError("Unrecognized first-release traces; run the full audit")
    return json.loads(gzip.decompress(raw))


def index(actor, count):
    return {(n, row["task"], row["branch"]): row for n in range(count) for row in actor["blocks"][str(n)]}


def reward(row):
    return 100 * row["rewards"].count("1") / HORIZON


def differences(left, right):
    """Only the first unequal choice is guaranteed to have the same input history."""
    grouped = {}
    for key, row in left.items():
        other = right[key]
        first = next((i for i, (a, b) in enumerate(zip(row["actions"], other["actions"]), 1) if a != b), None)
        cell = grouped.setdefault(
            "/".join(key[1:]), {"delta": [], "setup": [], "skill": [], "first_different_step": []}
        )
        cut = row["cut"]
        prior = row["rewards"][:cut].count("1") - other["rewards"][:cut].count("1")
        cell["setup"].append(100 * prior / HORIZON)
        cell["skill"].append(100 * (row["hit"] - other["hit"]) / row["total"])
        cell["delta"].append(reward(row) - reward(other))
        cell["first_different_step"].append(first)
    return grouped


def losses(candidate, reference):
    data = archive()
    diff = differences(index(data[candidate], BUNDLES), index(data[reference], BUNDLES))
    print(f"Exposed first release: {candidate} minus {reference}. No retraining.")
    print("Life            delta/100 = before + after   post-hit pp   same paths   first split (bundle:step)")
    for name, row in sorted(diff.items(), key=lambda pair: mean(pair[1]["delta"])):
        steps = row["first_different_step"]
        example = next((f"{i}:{t}" for i, t in enumerate(steps) if t), "-")
        total, setup = mean(row["delta"]), mean(row["setup"])
        print(
            f"{name:16} {total:+7.2f} {setup:+8.2f} {total - setup:+7.2f} {mean(row['skill']):+11.2f}"
            f"         {steps.count(None):2}/{len(steps)}          {example}"
        )


def check_actor(name):
    if name not in ACTORS:
        module, _, attr = name.partition(":")
        if not attr.isidentifier() or not all(part.isidentifier() for part in module.split(".")):
            raise ValueError("Use a panel actor or a trusted local module:factory(seed)")


def inputs(plan):
    """Conservative local source boundary; no dirty Git index or wall time in the key."""
    rule = plan["rule"]
    roots = [ROOT]
    if "v60" in [rule["candidate"], *rule["against"]]:
        roots.append(FREEZE)
    h = sha256()
    for root in roots:
        for location, dirs, names in os.walk(root):
            dirs[:] = sorted(
                d for d in dirs if not d.startswith(".") and d not in ("__pycache__", "build", "dist")
            )
            for name in sorted(f for f in names if f.endswith(".py")):
                p = Path(location) / name
                if not p.resolve().is_relative_to(root):
                    raise ValueError(f"Outside the source tree: {p}")
                h.update(str(p.relative_to(ROOT.parent)).encode() + b"\0" + p.read_bytes() + b"\0")
    packages = {}
    for name in ("numpy", "numba", "llvmlite"):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    keys = (
        "PYTHONHASHSEED",
        "OPENBLAS_NUM_THREADS",
        "NUMBA_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMBA_DISABLE_JIT",
        "PYTHONPATH",
    )
    return {
        "plan": watch.digest(plan),
        "python": sys.version,
        "packages": packages,
        "source": h.hexdigest(),
        "env": {k: os.environ.get(k) for k in keys},
    }


def builder(key):
    if key in ACTORS:
        return factory(key, FREEZE.resolve())[0]
    module, attr = key.split(":")
    root = ROOT.joinpath(*module.split("."))
    if not (root.with_suffix(".py").is_file() or (root / "__init__.py").is_file()):
        raise ValueError("Local factory must be in this checkout")
    fn = import_module(module)
    if not Path(fn.__file__).resolve().is_relative_to(ROOT):
        raise ImportError("Unexpected factory location")
    return getattr(fn, attr)


class Timed:
    def __init__(self, actor):
        self.actor = actor
        self.step_s = self.learn_s = 0.0

    @property
    def last_decision(self):
        return self.actor.last_decision

    def step(self, x):
        start = time.perf_counter()
        action = self.actor.step(x)
        self.step_s += time.perf_counter() - start
        return action

    def learn(self, y):
        start = time.perf_counter()
        self.actor.learn(y)
        self.learn_s += time.perf_counter() - start


def validate(row, tape, branch, name, live):
    expected = play(tape, branch, Trace(row), "replay")
    if name == "main" and 0 <= row["split"] <= row["compared"] <= HORIZON:
        expected.update(split=row["split"], compared=row["compared"])
    if expected != row:
        raise ValueError("Checkpoint does not replay")
    if branch != "live":
        for field in ("actions", "rewards"):
            if row[field][: tape.cut] != live[field][: tape.cut]:
                raise ValueError(f"Different {field} before exposure")


def cases(rule):
    for n in range(rule["pairs"]):
        for task in (rule["target"], rule["guard"]):
            tape = Tape(rule["cohort"], n, task)
            for branch in tape.branches:
                yield n, tape, branch


def warmup(actor, times):
    print(f"{actor} import")
    start = time.perf_counter()
    build = builder(actor)
    times["import_s"] = time.perf_counter() - start
    print(f"{actor} warm-up")
    start = time.perf_counter()
    dummy = build(0)
    dummy.step((0, 0, 0, 0.5))
    dummy.learn((0, 1, 1, 0))
    times["warmup_s"] = time.perf_counter() - start
    return build


def sample(build, tape, branch, actor):
    start = time.perf_counter()
    agent = Timed(build(tape.actor_seed))
    ready = time.perf_counter()
    row = play(tape, branch, agent, actor)
    return row, {
        "build_s": ready - start,
        "step_s": agent.step_s,
        "learn_s": agent.learn_s,
        "play_s": time.perf_counter() - ready,
    }


def collect(rule, actor, folder, seal, profile):
    """A completed life is the smallest durable state. Never restore an agent object."""
    rows = {}
    build = None
    times = dict.fromkeys(("import_s", "warmup_s", "build_s", "step_s", "learn_s", "play_s"), 0.0)
    times["new"] = 0
    for n, tape, branch in cases(rule):
        key = [actor, n, tape.task, branch]
        path = folder / f"{actor}-{n:02}-{tape.task}-{branch}.json"
        cached = path.exists()
        if cached:
            saved = watch.read(path)
            if saved["seal"] != seal or saved["key"] != key:
                raise ValueError("Checkpoint from a different run")
            row = saved["row"]
        else:
            if build is None:
                build = warmup(actor, times)
            print(f"{actor} {n} {tape.task}/{branch}")
            args = (build, tape, branch, actor)
            row, phase = profile.runcall(sample, *args) if profile else sample(*args)
            for name, value in phase.items():
                times[name] += value
            times["new"] += 1
        validate(row, tape, branch, actor, rows.get((n, tape.task, "live")))
        if not cached:
            watch.save(
                path, {"key": key, "seal": seal, "row": row, "phase": phase, "profiled": bool(profile)}
            )
        rows[n, tape.task, branch] = row
    return rows, times


def compare(rule, left, right):
    diff = differences(left, right)
    delta = {tag: mean(row["delta"]) for tag, row in diff.items()}
    live, null = (delta[rule["target"] + "/" + k] for k in ("live", "null"))
    pair = (live + null) / 2
    checks = {"pair": pair >= rule["gain"]}
    skill = {}
    for tag, value in delta.items():
        task, branch = tag.split("/")
        # On FAIR null twins the target is independent: a higher hit rate is not a skill.
        if branch != "null" or task not in FAIR:
            skill[tag] = mean(diff[tag]["skill"])
            if rule["skill_loss"] is not None:
                checks[tag + ":post-hit"] = skill[tag] >= -rule["skill_loss"]
        checks[tag] = value >= (rule["gain"] if tag == rule["target"] + "/live" else -rule["loss"])
    result = {
        "pair": pair,
        "change": live,
        "twin": null,
        "means": delta,
        "post_hit_pp": skill,
        "detail": diff,
        "rejected": [name for name, ok in checks.items() if not ok],
    }
    if rule["target"] in ("silent", "swap") and live > 0 > null:
        result["break_even_fraction"] = -null / (live - null)
    return result


def probe(place, profiling):
    folder = place.parent
    plan = watch.read(folder / "plan.json")
    if watch.read(place / "start.json")["plan"] != watch.digest(plan):
        raise ValueError("Plan drift")
    rule = plan["rule"]
    check_lock()
    meta = inputs(plan)
    binding = folder / "inputs.json"
    if not binding.exists():
        watch.save(binding, meta)
    if watch.read(binding) != meta:
        raise ValueError("Source, plan or runtime changed; do not reuse traces")
    cells = folder / "cells"
    cells.mkdir(exist_ok=True)
    name = rule["candidate"]
    references = {}
    timing = {}
    if rule["cohort"] == "first":
        old = archive()
        files_for(name, old[name]["id"]["sources"], FREEZE.resolve())
        references = {k: index(old[k], rule["pairs"]) for k in TABLES}
    else:
        for key in rule["against"]:
            references[key], timing[key] = collect(rule, key, cells, watch.digest(meta), None)
    profiler = cProfile.Profile() if profiling else None
    candidate, timing[name] = collect(rule, name, cells, watch.digest(meta), profiler)
    if profiler and timing[name]["new"]:
        with (place / "profile.txt").open("w") as stream:
            pstats.Stats(profiler, stream=stream).strip_dirs().sort_stats("time").print_stats(30)
    if meta != inputs(plan):
        raise ValueError("Source changed during probe")
    if rule["cohort"] == "first":
        old_rows = index(old[name], rule["pairs"])
        if any(row != old_rows[key] for key, row in candidate.items()):
            raise ValueError("Difference from published life; not a replication")
    results = {k: compare(rule, candidate, rows) for k, rows in references.items()}
    verdict = "DROP" if any(r["rejected"] for r in results.values()) else "INVESTIGATE"
    if rule["cohort"] == "first":
        verdict = "REPLICA ONLY / " + verdict
    watch.save(
        place / "decision.json",
        {"verdict": verdict, "timing": timing, "results": results, "source": meta["source"]},
    )
    print("Summary:")
    for ref, r in results.items():
        worst = min(r["post_hit_pp"], key=r["post_hit_pp"].get)
        print(
            f"{name} vs {ref}: pair {r['pair']:+.2f}, live {r['change']:+.2f}, twin {r['twin']:+.2f}; "
            f"lowest skill delta {worst} {r['post_hit_pp'][worst]:+.2f}pp; missed: {', '.join(r['rejected']) or 'none'}"
        )
    new = timing[name]["new"]
    phases = " ".join(f"{k}={v:.3f}" for k, v in timing[name].items() if k != "new")
    print(f"{new} new candidate lives: {phases}")
    print(verdict, "| exposed development, never qualification")


if __name__ == "__main__":
    _, mode, destination = sys.argv
    sys.argv = ["agent"]
    probe(Path(destination), mode == "profile")
