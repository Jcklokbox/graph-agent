"""Exposed development screen. No score here qualifies a new model."""

from collections import deque
from hashlib import sha256
from math import cos, pi, sqrt
from random import Random
from statistics import mean, stdev

from field_panel.controls import Discount

GRID = tuple((1 - cos(pi * (i + 0.5) / 8)) / 2 for i in range(8))


def seed(label):
    return int.from_bytes(sha256(label.encode()).digest()[:8], "big")


class Periodic:
    """Check a neglected option, stay for a run of successes, otherwise use recent means."""

    def __init__(self, seed, period=12, window=8):
        self.rng = Random(seed)
        self.rows = [deque(maxlen=window) for _ in range(2)]
        self.age = [0, 0]
        self.period = period
        self.check = None

    def step(self, x):
        if self.check is None:
            if max(self.age) >= self.period:
                self.check = self.age.index(max(self.age))
                self.a = self.check
            else:
                p, q = ((sum(row) + 0.5) / (len(row) + 1) for row in self.rows)
                self.a = self.rng.randrange(2) if p == q else int(q > p)
        else:
            self.a = self.check
        return self.a

    def learn(self, y):
        self.rows[self.a].append(y[-1])
        self.age[self.a] = 0
        self.age[1 - self.a] += 1
        if not y[-1]:
            self.check = None


class Blocks:
    def __init__(self, seed, hazard=0.01, length=32):
        self.rng = Random(seed)
        self.hazard = hazard
        self.length = [(1 - p**length) / (1 - p) for p in GRID]
        self.rows = [[1 / len(GRID)] * len(GRID) for _ in range(2)]

    def value(self, row):
        t = [l * w for l, w in zip(self.length, row)]
        return sum(p * k for p, k in zip(GRID, t)) / sum(t)

    def step(self, x):
        p, q = map(self.value, self.rows)
        self.a = self.rng.randrange(2) if abs(p - q) < 1e-12 else int(q > p)
        return self.a

    def learn(self, y):
        row = self.rows[self.a]
        scored = [w * (p if y[-1] else 1 - p) for p, w in zip(GRID, row)]
        z = sum(scored)
        self.rows[self.a] = [w / z for w in scored]
        h = self.hazard
        self.rows = [[(1 - h) * w + h / len(GRID) for w in row] for row in self.rows]


def life(i):
    rng = Random(seed(f"screen-v1|{i}"))
    first = rng.randrange(2)
    n = rng.choice((128, 192, 256))
    t = rng.randint(n // 4, 2 * n // 3)
    p = rng.uniform(0.48, 0.78)
    q = rng.uniform(0.1, p - 0.1)
    r = rng.uniform(p + 0.08, 0.985)
    return first, t, p, q, r, [rng.random() for _ in range(n)], rng.getrandbits(32)


def play(make, tape, change):
    first, t, p, q, r, coins, identity = tape
    actor = make(identity)
    n = len(coins)
    x = (0, 0, 0, 0.5)
    score = expected = hits = 0
    wait = n - t
    for j, u in enumerate(coins):
        action = actor.step(x)
        rate = p if action == first else r if j >= t and change else q
        if j >= t and action != first:
            wait = min(wait, j - t)
            hits += 1
        win = int(u < rate)
        score += win
        expected += rate
        x = (*x[:3], win)
        actor.learn(x)
    return score / n, expected / n, hits / (n - t), wait


def screen(actors, n=256):
    tapes = [life(i) for i in range(n)]
    pairs = {}
    print("policy             both   steady   better   rates   alt.steady  alt.better   wait", flush=True)
    for name, make in actors.items():
        rows = [(play(make, w, False), play(make, w, True)) for w in tapes]
        assert all(a[3] == b[3] for a, b in rows)
        pairs[name] = [(a[0] + b[0]) / 2 for a, b in rows]
        steady, better = ([mean(c) for c in zip(*side)] for side in zip(*rows))
        print(
            f"{name:<16} {mean(pairs[name]):.5f}  {steady[0]:.5f}  {better[0]:.5f}  "
            f"{(steady[1] + better[1]) / 2:.5f}   {steady[2]:.5f}   {better[2]:.5f}    {steady[3]:.1f}",
            flush=True,
        )
    for name in actors:
        if name != "blocks":
            delta = [a - b for a, b in zip(pairs["blocks"], pairs[name])]
            print(f"blocks - {name}: {mean(delta):+.5f} SE {stdev(delta) / sqrt(n):.5f}")


if __name__ == "__main__":
    screen(
        {"discount": Discount, "periodic": Periodic, "blocks": Blocks, "mean": lambda s: Blocks(s, length=1)}
    )
