"""Exposed retention checks for the second actor. Never an independent qualification.

Old tapes and recorded rivals are reused intentionally. All payments
are replayed; only the new actor and the strengthened sensory book need
to interact again.
"""

import argparse
import ast
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
from itertools import permutations, product
from pathlib import Path
from random import Random
from statistics import fmean

from field_panel.metrics import interval, summary
from field_panel.run import guard_counts
from field_panel.worlds import BUNDLES, bundle
from revisit.audit import relabel
from revisit.contest_actors import PRODUCT, build, check_source
from revisit.lives import TASKS, play, tape
from revisit.report import estimate
from revisit.track import ROOT, canonical
from revisit.transfer import POPS, SCENES, H, N, World

PREVIOUS = "2ab80cd79bc79acfb7bcb582a78978a94e3aefbb13c37065696b69712743ac59"


def invariance():
    class Mirror:
        def __init__(self, rng):
            self.rng = rng

        def choice(self, opts):
            if tuple(opts) != (0, 1):
                raise ValueError("Not a coupled tie")
            return 1 - self.rng.choice(opts)

    make = build("candidate")

    def reverse(seed):
        who = make(seed)
        who.rng = Mirror(who.rng)
        return who

    count = steps = 0
    for f in TASKS:
        base = tape("practice", 23, f)
        a, r = play(base, make, True)
        for order in permutations(range(3)):
            for mask in product(range(2), repeat=3):
                for swap in (0, 1):
                    alt = relabel(base, order, mask, swap)
                    b, s = play(alt, reverse if swap else make, True)
                    if r != s or any(int(i) ^ int(j) != swap for i, j in zip(a, b, strict=True)):
                        raise ArithmeticError((f, order, mask, swap))
                    count += 1
                    steps += len(a)
    return {"relabelings": count, "choices": steps}


def panel():
    code = check_source()
    first = json.loads((ROOT / "field_panel/data/first/summary.json").read_bytes())
    if first["cohort"] != "first" or first["panel"] != "field-1.0":
        raise ValueError("Wrong panel")
    old = first["actors"]["renew"]
    results = {}
    for key in ("candidate", "linked", "no-clock"):
        samples = [
            {(r["task"], r["branch"]): r for r in bundle("first", i, key, build(key))} for i in range(BUNDLES)
        ]
        row = summary(samples)
        gaps = [a - b for a, b in zip(row["observations"], old["observations"], strict=True)]
        row["vs_renew"] = interval(gaps)
        row["wins"] = sum(v > 0 for v in gaps)
        row["site_reward"] = {
            f: 100
            * fmean(
                sum(r["rewards"].count("1") for (k, _), r in data.items() if k == f)
                / sum(len(r["rewards"]) for (k, _), r in data.items() if k == f)
                for data in samples
            )
            for f in row["scores"]
        }
        results[key] = row
    src = Path(code.__file__).read_text()
    n, num = guard_counts(ast.parse(src))
    return {
        "product": PRODUCT,
        "exposed": "field-1.0/first",
        "lines": len(src.splitlines()),
        "guards": n,
        "numeric_guards": num,
        "reference": old,
        "results": results,
    }


class Book:
    def __init__(self, d, k, idx, seed):
        from graph_agent.revisit import _Views

        self.idx = idx
        self.book = _Views(d - 1, k)
        self.rng = Random(seed)

    def step(self, x):
        f = x[: self.idx] + x[self.idx + 1 :]
        p, b, _ = self.book.read(f, 0.04)
        values = [u + v for u, v in zip(p, b, strict=True)]
        ties = [a for a, v in enumerate(values) if max(values) - v <= 1.0e-12]
        self.action = self.rng.choice(ties) if len(ties) > 1 else ties[0]
        return self.action

    def learn(self, y):
        self.book.learn(self.action, y[self.idx], 0.95)


def replay(folder, k, i, name):
    record = json.loads((folder / f"{name}-{k}-{i:02}.json").read_bytes())
    if record.pop("digest") != sha256(canonical(record)).hexdigest():
        raise ValueError("Transfer digest mismatch")
    saved = record.pop("pairs")
    if record != {"source": PREVIOUS, "practice": False, "actor": name, "actions": k, "index": i} or set(
        saved
    ) != set(SCENES):
        raise ValueError("Not the exact previous transfer")
    return saved


def run_one(job, folder):
    k, i = job
    policy = check_source().RevisitAgent
    previous = {
        name: replay(folder, k, i, name) for name in ("revisit", "views", "installed", "excess", "local")
    }
    for task in SCENES:
        game = World(k, i, task)
        rows = {k: game.pair(saved=worlds[task])[1] for k, worlds in previous.items()}
        for name, who in (("candidate", policy), ("linked", Book)):
            trace, score = game.pair(build=who)
            if score != game.pair(saved=trace)[1]:
                raise ArithmeticError("Replay mismatch")
            rows[name] = score
        yield (k, i, task), rows


def whole(job, folder):
    return dict(run_one(job, folder))


def transfer(folder, jobs):
    items = product(POPS, range(N))
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        rows = {at: r for group in pool.map(partial(whole, folder=folder), items) for at, r in group.items()}
    first = next(iter(rows.values()))

    def score(name, metric, vs=False, tasks=SCENES):
        def at(k, i, f):
            values = rows[k, i, f]
            val = values[name][metric]
            return values["candidate"][metric] - val if vs else val

        return estimate({str(k): [fmean(at(k, i, f) for f in tasks) for i in range(N)] for k in POPS})

    columns = first["candidate"]
    return {
        "exposed": "transfer-1",
        "prior": PREVIOUS,
        "product": PRODUCT,
        "decisions_per_actor": len(rows) * H * 2,
        "scores": {a: {m: score(a, m) for m in columns} for a in first},
        "differences": {a: {m: score(a, m, True) for m in columns} for a in first if a != "candidate"},
        "families": {
            f: {a: {m: score(a, m, tasks=(f,))["mean"] for m in columns} for a in first} for f in SCENES
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("panel", "transfer", "rename"))
    parser.add_argument("--folder", type=Path, help="Prior transfer ledger")
    parser.add_argument("--jobs", type=int, choices=range(1, 7), default=1)
    args = parser.parse_args()
    if args.case == "transfer":
        if not args.folder:
            parser.error("Need previous --folder")
        result = transfer(args.folder, args.jobs)
    elif args.case == "panel":
        result = panel()
    else:
        result = invariance()
    print(canonical(result).decode())
