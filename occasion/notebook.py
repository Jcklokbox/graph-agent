"""Simple conditional memory with ordinary notebook rows, no motion graph."""

from collections import deque
from math import exp, log, sqrt
from random import Random

from graph_agent.revisit import _Claim, _evidence, _ties

from journey.controller import suffix


class Entry:
    def __init__(self):
        self.choices = {}
        self.gain = 0.0
        self.nuisance = 0.0

    def add(self, key, n, a, r, b):
        if key not in self.choices:
            self.choices[key] = _Claim(1), _Claim(n)
        prior, row = self.choices[key]
        self.gain += log(_evidence(row.rate(a), r) / b)
        self.nuisance += log(_evidence(prior.rate(0), r) / b)
        prior.visit(0, r, 0.95)
        row.visit(a, r, 0.95)


class Prefix:
    """Infer a useful history length and where to read the invoice.
    The null book optionally sees the same histories, but no commands.
    """

    def __init__(self, d, n, v, seed, *, width=3, control=True, unordered=False, transfer=True):
        self.n, self.v, self.rng = n, v, Random(seed)
        self.width = 1 if unordered else width
        self.control, self.unordered, self.transfer = control, unordered, transfer
        self.recent = {}
        self.books = {}
        self.past = deque(maxlen=32)

    def keys(self, path):
        seq = []
        for h, _, _ in path[1:]:
            if not seq or h != seq[-1]:
                seq.append(h)
        if self.unordered:
            return ((), frozenset(seq))
        return ((), *(tuple(seq[-i:]) for i in range(1, self.width + 1)))

    def settle(self, f, path):
        a = path[0][1]
        slots = {"now": path[0][2], "end": path[-1][2]}
        seen = set()
        for i in range(1, len(path)):
            h = path[i][0]
            if h not in seen:
                if len(seen) == 3:
                    break
                slots[len(seen), "entry"] = path[i - 1][2]
                slots[len(seen), "exit"] = path[i][2]
                seen.add(h)
        slots["sum"] = min(1, max(0, 0.5 + sum(r - 0.5 for _, _, r in path)))
        for key, r in slots.items():
            tab = self.books[f]
            if key not in tab:
                tab[key] = _Claim(1), [Entry() for _ in range(self.width + 1)]
            base, columns = tab[key]
            common = _evidence(base.rate(0), r)
            base.visit(0, r, 0.95)
            for k, cell in enumerate(columns):
                cell.add(self.recent[f][k], self.n, a, r, common)

    def step(self, x):
        f = x[: self.v] + x[self.v + 1 :]
        path = suffix(self.past, f)
        if f not in self.books:
            self.books[f] = {}
        if path:
            self.settle(f, path)
        self.recent[f] = self.keys(path or ())
        top = -1e99
        row = pool = None
        for base, columns in self.books[f].values():
            offset = 0.0
            if self.control:
                peak = max(c.nuisance for c in columns)
                offset = peak + log(sum(exp(c.nuisance - peak) for c in columns) / len(columns))
            for k, cell in enumerate(columns):
                val = cell.gain - offset
                if val > top:
                    top = val
                    pool = columns[0].choices[()][1]
                    key = self.recent[f][k]
                    row = cell.choices[key][1] if key in cell.choices else None
        if row is None:
            row = pool if pool is not None and self.transfer else _Claim(self.n)
        scores = []
        for a in range(self.n):
            correction = 0
            if self.transfer and pool is not None and row is not pool:
                correction = (1 - row.survival[a]) * (pool.rate(a) - 0.5)
            scores.append(row.rate(a) + correction + 0.04 * sqrt(row.missed[a]))
        ties = _ties(scores)
        action = ties[0] if len(ties) == 1 else self.rng.choice(ties)
        self.pending = f, action
        return action

    def learn(self, y):
        self.past.append((*self.pending, y[self.v]))
