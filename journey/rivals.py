"""Small counterproposals: which return bill, if any, deserves the credit?"""

from collections import deque
from functools import partial
from math import sqrt
from random import Random

from graph_agent.revisit import RevisitAgent, _Claim, _ties

from journey.controller import RouteAgent, suffix


class Ticket:
    """Simple first-return notebook. Record one reward, not a whole noisy trip."""

    def __init__(self, d, n, v, seed, *, position=-1, window=32, price=0.04, retention=0.95):
        self.index, self.n = v, n
        self.rng = Random(seed)
        self.trail = deque(maxlen=window)
        self.rows = {}
        self.position, self.price, self.retention = position, price, retention

    def step(self, x):
        f = tuple(z for j, z in enumerate(x) if j != self.index)
        if f not in self.rows:
            self.rows[f] = _Claim(self.n)
        row = self.rows[f]
        path = suffix(self.trail, f)
        if path:
            event = path[min(self.position, len(path) - 1)]
            row.visit(path[0][1], event[2], self.retention)
        scores = tuple(row.rate(a) + self.price * sqrt(row.missed[a]) for a in range(self.n))
        ties = _ties(scores)
        a = self.rng.choice(ties) if len(ties) > 1 else ties[0]
        self.pending = f, a
        return a

    def learn(self, y):
        self.trail.append((*self.pending, float(y[self.index])))


class Pad:
    def __init__(self, d, n, v, seed, delay=0, mode="local", price=0.04):
        self.n = n
        self.v = v
        self.delay = delay
        self.mode = mode
        self.price = price
        self.rng = Random(seed)
        self.rows = {}
        self.trail = []

    def step(self, x):
        key = () if self.mode == "all" else tuple(z for i, z in enumerate(x) if i != self.v)
        self.row = self.rows.setdefault(key, [[0.0, 0.0, 0] for _ in range(self.n)])
        q = [(w + 0.5) / (c + 1.0) + self.price * sqrt(k) for w, c, k in self.row]
        self.a = self.rng.choice([a for a, r in enumerate(q) if r >= max(q) - 1.0e-12])
        return self.a

    def learn(self, y):
        self.trail.append((self.row, self.a, float(y[self.v])))
        if len(self.trail) <= self.delay:
            return
        old, a, first = self.trail.pop(0)
        reward = first if self.delay == 0 else 0.5 * (first + float(y[self.v]))
        for j, (w, c, k) in enumerate(old):
            if a == j:
                keep = min(1.0, 32 / (c + 1))
                old[j] = [w * keep + reward, c * keep + 1.0, 0]
            else:
                old[j] = [0.95 * w, 0.95 * c, k + 1]


class Docket(Pad):
    def __init__(self, *args, style="mean", **kw):
        super().__init__(*args, **kw)
        self.active = {}
        self.style = style

    def step(self, x):
        self.f = f = tuple(z for j, z in enumerate(x) if j != self.v)
        if f in self.active:
            a, r, n = self.active.pop(f)
            self.row, self.a = self.rows[f], a
            z = r / n if self.style == "mean" else 0.5 + (r - 0.5 * n) / sqrt(n)
            y = [0.0] * (self.v + 1)
            y[self.v] = z
            super().learn(y)
        return super().step(x)

    def learn(self, y):
        self.active[self.f] = [self.a, 0.0, 0]
        for row in self.active.values():
            row[1] += float(y[self.v])
            row[2] += 1


PRIMARY = "route"
RIVALS = {
    "parent": RevisitAgent,
    "arrive": partial(RouteAgent, crossing=False),
    "local": Pad,
    "excess": partial(Docket, style="excess"),
    "trip": Docket,
    "first": partial(Ticket, position=0),
    "after1": partial(Ticket, position=1),
    "after2": partial(Ticket, position=2),
    "after3": partial(Ticket, position=3),
    "last": Ticket,
    "lags": partial(RouteAgent, transfer=False, fixed=True, entrant=False),
}
CONTROLS = {
    "no-link": partial(RouteAgent, transfer=False),
    "no-fee": partial(RouteAgent, debit=False),
    "no-clock": partial(RouteAgent, price=0, retention=1),
    "no-premium": partial(RouteAgent, price=0),
}
FACTORY = {PRIMARY: RouteAgent, **RIVALS, **CONTROLS}
