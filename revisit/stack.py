"""One compact competitor, combining the strongest *kinds* of simple memory.

This is an extra challenge, never a substitution into the locked study.
"""

from collections import defaultdict
from itertools import combinations
from math import sqrt

from revisit.notebooks import Transitions


class Stack(Transitions):
    """Table keys compete on paid outcomes. No history model assumes a particular reward pair."""

    def __init__(self, seed):
        super().__init__(seed)
        self.last = {}
        self.source = {}
        self.questions = tuple((i, b, j) for i in range(3) for b in (0, 1) for j in range(3) if j != i)
        self.masks = [key for size in range(4) for key in combinations(range(3), size)]
        self.rows = defaultdict(lambda: [[0.0, 0.0, 0], [0.0, 0.0, 0]])
        # Half for current facts, a quarter for a remembered signal, a quarter for consequences.
        self.prior = (
            [0.5 / len(self.masks)] * len(self.masks)
            + [0.25 / len(self.questions)] * len(self.questions)
            + [0.25]
        )
        self.local = {}

    def step(self, x):
        self.frame = f = x[:3]
        p = self.last.get(f)
        readings = [self.source.get((i, b), (None,) * 3)[j] for i, b, j in self.questions]
        keys = [tuple(f[j] for j in mask) for mask in self.masks] + [(f, z) for z in readings]
        self.book = [self.rows[i, k] for i, k in enumerate(keys)] + [self.rows[f, p]]

        def merit(row):
            return [(w + 0.5) / (n + 1.0) + 0.04 * sqrt(k) for w, n, k in row]

        margin = [b - a for a, b in map(merit, self.book)]
        if p is not None:
            margin[-1] += self._carry(*merit(self.rows[f, 0]), *merit(self.rows[f, 1]))
        weights = self.local.setdefault(f, self.prior)
        q = sum(w * d for w, d in zip(weights, margin, strict=True))
        self.action = self.rng.randrange(2) if abs(q) <= 1.0e-12 else int(q > 0)
        return self.action

    def learn(self, y):
        f, a, r = self.frame, self.action, y[-1]
        mass = []
        for weight, row in zip(self.local[f], self.book, strict=True):
            w, n, _ = row[a]
            mass.append(weight * ((w if r else n - w) + 0.5) / (n + 1.0))
            keep = min(1.0, 32 / (n + 1.0))
            row[a] = [w * keep + r, n * keep + 1.0, 0]
            w, n, k = row[1 - a]
            row[1 - a] = [0.95 * w, 0.95 * n, k + 1]
        total = sum(mass)
        self.local[f] = [0.995 * w / total + 0.005 * p for w, p in zip(mass, self.prior, strict=True)]
        self.last[f] = a
        for i, b in enumerate(f):
            self.source[i, b] = f
