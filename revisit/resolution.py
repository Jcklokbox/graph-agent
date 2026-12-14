"""Independent check of a fractional-reward change, not an extra binary contest."""

import argparse
import importlib.util
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import cache, partial
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random
from statistics import fmean

from revisit.contest import COHORTS, PART, check, games, signature
from revisit.contest_actors import PRODUCT
from revisit.lives import N, play
from revisit.pilot import seed
from revisit.quiet import Quiet, policy, sweep
from revisit.report import estimate
from revisit.riskdev import Linked
from revisit.scoring import pack
from revisit.track import canonical

GRADED = "0b6349ff042273f235057ccbd05af4952c252e4ef05989ab3aac9e8dbe5d1bf3"
CHANNELS = ("exact", "jitter", "four", "mixture", "usual_exact", "alternative_exact")
LENGTHS = {"glass": 176, "wire": 248, "prism": 320}
REPS = 32


@cache
def graded():
    import graph_agent.revisit as code

    if sha256(Path(code.__file__).read_bytes()).hexdigest() != GRADED:
        raise ValueError("Expected the separately pinned meter correction")
    return partial(code.RevisitAgent, 4, 2, 3)


@cache
def previous(file):
    if sha256(file.read_bytes()).hexdigest() != PRODUCT:
        raise ValueError("Expected the fixed contest actor")
    spec = importlib.util.spec_from_file_location("prior_revisit", file)
    code = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = code
    spec.loader.exec_module(code)
    return partial(code.RevisitAgent, 4, 2, 3)


def fixed(case):
    return sweep(case, graded())


def known(pool, folder):
    old = json.loads((folder / "quiet.json").read_bytes())
    if old["product"] != PRODUCT:
        raise ValueError("Different baseline")
    cases = [Quiet(*x) for x in product((0.55, 0.65, 0.75, 0.85), (0.15, 0.35), (0, 1), (False, True))]
    rows = dict(zip(cases, pool.map(fixed, cases), strict=True))
    before, after = old["all"]["candidate"], {k: fmean(r[k] for r in rows.values()) for k in rows[cases[0]]}
    high = fmean(row["finish"] for c, row in rows.items() if c.usual == 0.85)
    return {
        "passed": after["earned"] >= before["earned"] + 0.40
        and after["steady"] >= before["steady"] - 0.25
        and after["first_third"] >= 90
        and high >= 90,
        "previous": before,
        "new": after,
        "finish_high": high,
        "cases": {c.tag(): v for c, v in rows.items()},
    }


def bins(job):
    folder, s, i = job
    meta = {"participant": "candidate", "cohort": s, "start": i, "source": signature()}
    records = check(json.loads((folder / f"candidate-{s}-{i:02d}.json").read_bytes()), meta)
    checked = 0
    for game, ref in zip(games(s, i).values(), records, strict=True):
        now = pack(play(game, graded(), False) + play(game, graded(), True))
        if now != ref:
            raise ArithmeticError(f"Binary regression in {s}/{i}")
        checked += 2 * len(game.offers)
    return checked


def game(cohort, number, channel):
    root = f"meter-check|{cohort}|{number}|{channel}|"
    v = Random(seed(root + "rates"))
    n = LENGTHS[cohort]
    p = v.uniform(0.56, 0.89)
    q = v.uniform(0.04, min(0.50, p - 0.15))
    r = v.uniform(p + 0.04, min(0.99, p + 0.35))
    cut = v.randint(n // 3, 2 * n // 3)
    names = Random(seed(root + "names"))
    old, bit = names.randrange(2), names.randrange(3)
    signal = Random(seed(root + "signal"))
    noise = Random(seed(root + "meter"))

    def frame():
        return (0, 0, 0) if cohort == "glass" else tuple(signal.choices((0, 1), k=3))

    def reading(x, usual, u):
        if (
            channel == "exact"
            or (channel == "usual_exact" and usual)
            or (channel == "alternative_exact" and not usual)
        ):
            return x
        if channel == "jitter":
            return x + 0.2 * min(x, 1 - x) * (2 * u[0] - 1)
        if channel == "four":
            return sum(y < x for y in u) / 4
        if channel == "mixture" and u[1] < 0.5:
            return x
        return int(u[0] < x)

    frames = [frame() for _ in range(n + 1)]
    data = []
    for f in frames[:-1]:
        incumbent = old ^ (f[bit] if cohort == "prism" else 0)
        coins = [[noise.random() for _ in range(4)] for _ in range(2)]
        m = coins[1 - incumbent]
        data.append(
            (incumbent, reading(p, True, coins[incumbent]), reading(q, False, m), reading(r, False, m))
        )
    return seed(root + "actor"), cut, frames, data


def pair(tape, create):
    identity, cut, frames, data = tape
    n = len(data)
    lines = []
    for change in (False, True):
        who = create(identity)
        x = (*frames[0], 0.5)
        actions, rewards = [], []
        for t, (old, p, q, r) in enumerate(data):
            a = who.step(x)
            if a not in (0, 1):
                raise ValueError("Invalid action")
            pay = p if a == old else r if change and t >= cut else q
            x = (*frames[t + 1], pay)
            who.learn(x)
            actions.append(a)
            rewards.append(pay)
        lines.append((actions, rewards))
    (a0, y0), (a1, y1) = lines
    split = next((i for i in range(n) if y0[i] != y1[i]), n)
    if split < cut or a0[: split + 1] != a1[: split + 1]:
        raise ArithmeticError("Anticipated hidden payment")
    return {
        "earned": 50 * (fmean(y0) + fmean(y1)),
        "steady": 100 * fmean(y0),
        "improved": 100 * fmean(y1),
        "post": 100 * fmean(y1[cut:]),
    }


def one(job):
    file, s, i = job
    actors = {"graded": graded(), "previous": previous(file), "table": Linked}
    actors.update((k, policy(k)) for k in ("period16", "period36", "period64"))
    for c in CHANNELS:
        t = game(s, i, c)
        yield (s, i, c), {a: pair(t, k) for a, k in actors.items()}


def bundle(job):
    return dict(one(job))


def fresh(pool, file):
    jobs = product((file,), LENGTHS, range(REPS))
    data = {k: v for group in pool.map(bundle, jobs) for k, v in group.items()}
    actors = next(iter(data.values()))

    def delta(name, metric, base=None, channels=CHANNELS):
        def val(s, i, c):
            values = data[s, i, c]
            return values[name][metric] - (values[base][metric] if base else 0)

        result = estimate({s: [fmean(val(s, i, c) for c in channels) for i in range(REPS)] for s in LENGTHS})
        del result["floor"]
        return result

    scores = {name: {m: delta(name, m) for m in actors[name]} for name in actors}
    differences = {k: {m: delta("graded", m, k) for m in actors[k]} for k in actors if k != "graded"}
    channels = {c: delta("graded", "earned", "previous", (c,)) for c in CHANNELS}
    d = differences["previous"]
    return {
        "passed": d["earned"]["mean"] >= 0.20
        and min(d[m]["ci95"][0] for m in ("earned", "post")) > 0
        and d["steady"]["ci95"][0] > -0.50
        and min(v["mean"] for v in channels.values()) > -0.75,
        "scores": scores,
        "differences": differences,
        "channels": channels,
        "pairs": len(data),
        "choices_each": sum(LENGTHS.values()) * REPS * len(CHANNELS) * 2,
        "rows": {f"{s}/{i}/{c}": row for (s, i, c), row in data.items()},
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("previous", type=Path)
    cli.add_argument("--jobs", type=int, choices=range(1, 9), default=1)
    args = cli.parse_args()
    graded()
    previous(args.previous)
    result = {"before": PRODUCT, "after": GRADED, "passed": False}
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        result["known"] = known(pool, args.folder)
        if result["known"]["passed"]:
            result["fresh"] = fresh(pool, args.previous)
            if result["fresh"]["passed"]:
                items = product((args.folder / "contest",), COHORTS, range(0, N, PART))
                result["matched"] = sum(pool.map(bins, items))
                result["passed"] = result["matched"] == 746496
    print(canonical(result).decode())


if __name__ == "__main__":
    main()
