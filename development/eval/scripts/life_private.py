"""Should a stable alternative keep a volatile action's clock slow?

From development/: python -m eval.scripts.life_private --example 0
"""

from dataclasses import dataclass
from itertools import product
from random import Random
from statistics import mean
from types import SimpleNamespace

from eval.scripts.life_predict import GAPS, LOCAL, STEP, VISITS, WARM
from eval.scripts.quiet_probe import paired
from eval.scripts.revision_probe import main
from research.life_agent import Lifetimes, clocks

N, START = 48, 2421000
KINDS = ("step", "visit")
SHARES = (0.5, 0.15)
WORLDS = ("both", "one")


@dataclass(frozen=True)
class Result:
    tape: int
    kind: str
    share: float
    world: str
    target_n: int
    common: float
    separate: float
    common_target: float
    separate_target: float
    shared_uses: float
    incumbent_uses: float
    target_uses: float


def observations(seed, kind, share, world):
    rng = Random(seed)
    high = rng.randrange(2)
    for _ in range(VISITS):
        gap = rng.choice(GAPS)
        h = 1 - (1 - STEP) ** gap if kind == "step" else LOCAL
        redraw, fresh = rng.random(), rng.randrange(2)
        if redraw < h:
            high = fresh
        a = int(rng.random() < share)
        # Match the entire target history, not just its reward rate.
        # The only change is the other action: opposed or constant.
        p = 0.9 if a == high else 0.3
        if world == "one" and not a:
            p = 0.6
        yield gap, a, int(rng.random() < p)


def run(i, kind, share, world, *, start=START):
    timer = SimpleNamespace(events=0)
    shared = Lifetimes(timer, clocks(0.02))
    solo = Lifetimes(timer, clocks(0.02), separate=True)
    total = [0.0, 0.0]
    target = [0.0, 0.0]
    uses = [0.0, 0.0, 0.0]
    tested = 0
    for t, (gap, a, y) in enumerate(observations(start + i, kind, share, world)):
        timer.events += gap
        if t >= WARM:
            views = shared.view, solo.view
            tested += a
            for j, d in enumerate(views):
                error = (d.rates[a] - y) ** 2
                total[j] += error
                target[j] += a * error
            for k, reading in enumerate(views[0].clocks + views[1].clocks):
                uses[k] += reading.useful
        shared.observe(a, y)
        solo.observe(a, y)
    n = VISITS - WARM
    return Result(
        i,
        kind,
        share,
        world,
        tested,
        *(x / n for x in total),
        *(x / tested for x in target),
        *(x / n for x in uses),
    )


def block(i):
    return [run(i, k, s, w) for k, s, w in product(KINDS, SHARES, WORLDS)]


def display(rows):
    by = {(r.tape, r.kind, r.share, r.world): r for r in rows}
    keys = set(product(range(N), KINDS, SHARES, WORLDS))
    if len(by) != len(rows) or set(by) != keys:
        raise ValueError("Missing or repeated comparison")
    print(
        "Brier common minus separate (positive favors separate), all and target. Mean uses: shared, incumbent, target."
    )
    for k, s, w in product(KINDS, SHARES, WORLDS):
        g = [by[i, k, s, w] for i in range(N)]
        if any(
            not r.target_n
            or r.target_n != by[r.tape, k, s, "both"].target_n
            or r.separate_target != by[r.tape, k, s, "both"].separate_target
            for r in g
        ):
            raise ValueError("Unrelated rewards changed the separately estimated target")
        print(
            f"{k:5} {s:.2f} {w:4} all {paired([r.common - r.separate for r in g])}, "
            f"target {paired([r.common_target - r.separate_target for r in g])}, "
            f"uses {mean(r.shared_uses for r in g):.2f} {mean(r.incumbent_uses for r in g):.2f} {mean(r.target_uses for r in g):.2f}"
        )


def example(i):
    print(*block(i), sep="\n")


if __name__ == "__main__":
    main(__doc__, N, block, display, example, Result)
