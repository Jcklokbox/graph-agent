"""What did a trial buy over the whole noisy future?

From development/: python -m eval.scripts.return_fork --example 0
"""

from itertools import product
from random import Random
from statistics import mean

from eval.scripts.quiet_probe import paired
from eval.scripts.revision_probe import POST, WORLDS, Direct, Result, history, main
from research.event_agent import EventAgent
from research.return_agent import GRID, Drift, ReturnAgent, consider

N, START = 48, 1860000
POLICIES = ("share", "off", "thompson", "draw", "local", "return")


class Local:
    """No planning or context. The same rate law as the new controller."""

    def __init__(self, seed, draw):
        self.rng, self.draw = Random(seed), draw
        self.frames = {}
        self.pending = None
        self.clock = 0

    def step(self, x):
        if self.pending is not None:
            raise RuntimeError("Missing observation")
        place = x[:-1]
        if place not in self.frames:
            self.frames[place] = (Drift(0.02), self.clock, 0.0)
        model, stamp, count = self.frames[place]
        count *= 0.98 ** (self.clock - stamp)
        if self.draw:
            scores = [self.rng.choices(GRID, weights=w)[0] for w in model.mass]
        else:
            p = model.view.rates
            scores = [p[a] + count * consider(w, (0, 1), p[1 - a]).gain for a, w in enumerate(model.mass)]
        left, right = scores
        u = self.rng.randrange(2) if abs(left - right) < 1e-10 else int(right > left)
        self.pending = place, model, count, u
        return u

    def learn(self, y):
        place, model, count, u = self.pending
        model.observe(u, y[-1])
        self.clock += 1
        self.frames[place] = model, self.clock, 0.98 * (1 + count)
        self.pending = None


def actor(sensors, seed, p):
    if p == "share":
        return EventAgent(sensors, seed, share=True)
    if p in ("off", "return"):
        return ReturnAgent(sensors, seed, retention=0.98 if p == "return" else 0)
    if p == "thompson":
        return Direct(seed, True)
    if p in ("draw", "local"):
        return Local(seed, p == "draw")
    raise ValueError(p)


def block(i):
    return [r for p in POLICIES for r in history(i, p, start=START, factory=actor)]


def summary(rows, policies):
    target = policies[-1]
    by_key = {(r.tape, r.policy, r.world): r for r in rows}
    keys = set(product(range(N), policies, WORLDS))
    if len(rows) != len(keys) or set(by_key) != keys:
        raise ValueError("Missing or repeated continuation")
    print("Conditional on the fork. Reward, preferred fraction, first 8 and last 16.")
    for p in policies:
        print(p)
        for w in WORLDS:
            group = [by_key[i, p, w] for i in range(N)]
            print(
                f"{w:8}",
                *(
                    f"{mean(getattr(r, k) for r in group) / length:.4f}"
                    for k, length in [("earned", POST), ("correct", POST), ("first", 8), ("last", 16)]
                ),
            )
    print(f"{target.capitalize()} minus control. Paired reward per action, SE over histories.")
    for p in policies[:-1]:

        def delta(world, p=p):
            return [(by_key[i, target, world].earned - by_key[i, p, world].earned) / POST for i in range(N)]

        steady, silent = delta("noisy"), delta("silent")
        mix = list(map(mean, zip(steady, silent)))
        print(
            f"{p:10} balanced {paired(mix)} ({sum(x > 0 for x in mix)} wins, {sum(x == 0 for x in mix)} ties), "
            f"stable {paired(steady)}, silent {paired(silent)}, strong reverse {paired(delta('reverse'))}"
        )


def display(rows):
    summary(rows, POLICIES)


def example(i):
    # A running decision trace, not another test score or a forced choice.
    rng = Random(1850000 + i)
    a = ReturnAgent(2, seed=rng.getrandbits(32))
    x = (0, 1, 0.5)
    for t in range(160):
        u = a.step(x)
        d = a.last_decision
        y = int(rng.random() < (0.65 if u else 0.35))
        if d.offer.base[1 - u] > d.offer.base[u] + 1e-9:
            print(f"Trial credit reversed a strict preference at visit {t + 1}.")
            print(d.explain())
            print(f"Then and only then earned {y}.")
            return
        x = (*x[:2], y)
        a.learn(x)
    print("Trial credit did not reverse a strict preference.")


if __name__ == "__main__":
    main(__doc__, N, block, display, example, Result)
