"""What makes reward evidence stale when the chosen observations are fixed?

From development/: python -m eval.scripts.life_predict --example 0
"""

from dataclasses import dataclass
from itertools import product
from random import Random
from statistics import mean
from types import SimpleNamespace

from eval.scripts.quiet_probe import paired
from eval.scripts.revision_probe import main
from research.life_agent import Clock, Lifetimes, clocks

N, START = 64, 2261000
WARM, VISITS = 128, 384
GAPS = (1, 1, 1, 1, 1, 3, 7, 17)
STEP = 0.025
LOCAL = 1 - mean((1 - STEP) ** g for g in GAPS)
WORLDS = ("step", "visit", "noisy")
RATES = (0.0, 0.005, 0.02, 0.05, 0.1, 0.25)


@dataclass(frozen=True)
class Result:
    tape: int
    world: str
    life: float
    scrambled: float
    fixed: float
    timed: float
    fade: float
    best_decay: float
    visit_mass: float
    useful: float
    short: float
    long: float


def stream(seed, world):
    # The complete action schedule is independent of every learner.
    rng = Random(seed)
    best = rng.randrange(2)
    for _ in range(VISITS // len(GAPS)):
        actual = list(GAPS)
        other = list(GAPS)
        rng.shuffle(actual)
        rng.shuffle(other)
        for g, fake in zip(actual, other):
            h = {"step": 1 - (1 - STEP) ** g, "visit": LOCAL, "noisy": 0}[world]
            replace, next_best = rng.random(), rng.randrange(2)
            if replace < h:
                best = next_best
            a = rng.randrange(2)
            success = 0.65 if world == "noisy" else 0.9
            y = int(rng.random() < (success if a == best else 1 - success))
            yield g, fake, a, y


class Discount:
    """Exponentially discounted win and trial counts for each action."""

    def __init__(self, local, h):
        self.by_visit, self.h = local, h
        self.rows = [(0.0, 0.0)] * 2
        self.loss = 0.0

    def observe(self, gap, a, y, count):
        keep = (1 - self.h) ** (1 if self.by_visit else gap)
        self.rows = [(keep * w, keep * n) for w, n in self.rows]
        w, n = self.rows[a]
        if count:
            self.loss += ((w + 0.5) / (n + 1) - y) ** 2
        self.rows[a] = (w + y, n + 1)


def run(i, world, start=START):
    time = SimpleNamespace(events=0)
    wrong = SimpleNamespace(events=0)
    life = Lifetimes(time, clocks(0.02))
    models = (
        life,
        Lifetimes(wrong, clocks(0.02)),
        Lifetimes(time, [Clock(True, 0.02)]),
        Lifetimes(time, [Clock(False, 0.02)]),
    )
    baselines = {(local, h): Discount(local, h) for local, h in product((False, True), RATES)}
    loss = [0.0] * len(models)
    local = useful = short = long = 0.0
    for t, (gap, fake, a, y) in enumerate(stream(start + i, world)):
        time.events += gap
        wrong.events += fake
        count = t >= WARM
        for j, m in enumerate(models):
            if count:
                d = m.view
                loss[j] += (d.rates[a] - y) ** 2
                if m is life:
                    local += d.visit_weight
                    useful += d.useful
                    # Two horizons, one posterior. No fabricated outcomes.
                    short += sum(w * h.survival(1) for w, h in zip(m.beliefs[0], m.laws))
                    long += sum(w * h.survival(max(GAPS)) for w, h in zip(m.beliefs[0], m.laws))
            m.observe(a, y)
        for model in baselines.values():
            model.observe(gap, a, y, count)
    n = VISITS - WARM
    fade = baselines[True, 0.05].loss
    best = min(b.loss for b in baselines.values())
    return Result(i, world, *(v / n for v in (*loss, fade, best, local, useful, short, long)))


def block(i):
    return [run(i, w) for w in WORLDS]


def display(rows):
    by_key = {(r.tape, r.world): r for r in rows}
    keys = set(product(range(N), WORLDS))
    if len(rows) != len(keys) or set(by_key) != keys:
        raise ValueError("Missing or repeated history")
    print(f"Per-step renewal {STEP:.4f}, matched per-visit renewal {LOCAL:.4f}.")
    print("Brier: learned, scrambled, fixed visit, fixed step, .95 decay, hindsight decay.")
    print("Then: visit-clock mass, useful count, survival at short/long gaps.")
    for w in WORLDS:
        group = [by_key[i, w] for i in range(N)]
        print(
            f"{w:7}",
            *(f"{mean(getattr(r, k) for r in group):.4f}" for k in tuple(Result.__annotations__)[2:]),
        )
        for field in ("scrambled", "fixed", "timed", "fade", "best_decay"):
            # Positive means the learned prediction reduced squared error.
            print(f"  {field:10} minus learned: {paired([getattr(r, field) - r.life for r in group])}")
    d = [by_key[i, "visit"].visit_mass - by_key[i, "step"].visit_mass for i in range(N)]
    print(f"Visit weight, visit process minus step process: {paired(d)}, {sum(x > 0 for x in d)}/{N}")


def example(i):
    print(*block(i), sep="\n")


if __name__ == "__main__":
    main(__doc__, N, block, display, example, Result)
