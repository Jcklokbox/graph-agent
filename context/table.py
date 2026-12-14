"""An unguided table with the contender's statistical machinery, not its map."""

from collections import deque
from math import hypot, sqrt
from random import Random

from graph_agent.revisit import _ties

from context.agent import Bill, RenewingRow, warrant
from journey.controller import suffix


def positions(trip):
    """Fixed offsets and first three unique arrivals; never learn travel edges."""
    first = {}
    for j in range(1, len(trip)):
        if len(first) == 3:
            break
        first.setdefault(trip[j][0], j)
    yield trip[0][2]
    yield trip[-1][2]
    yield min(1, max(0, 0.5 + sum(r - 0.5 for _, _, r in trip)))
    for i in first.values():
        yield trip[i - 1][2]
        yield trip[i][2]


class Notebook:
    """Up to nine order-based bills per observation and a split predicate.

    Predict, age, revise and recheck using the same measurements as the
    candidate. No action-dependent motion contrast, abstract sensor
    projection or pooled destination prices. This deliberately strong
    simple competitor can use the best split even on a negative margin.
    """

    def __init__(self, n_inputs, n_actions, value_index, seed=0):
        self.past = deque(maxlen=32)
        self.n, self.v, self.rng = n_actions, value_index, Random(seed)
        self.offers, self.last = {}, {}
        self.pending = None

    def choose(self, key, trip):
        pages = self.offers.setdefault(key, {})
        for i, cash in enumerate(positions(trip)):
            if i not in pages:
                pages[i] = Bill(self.n, RenewingRow)
            pages[i].add(self.last[key], trip[0][1], cash, 0.95)
        seen = self.last[key] = tuple(dict.fromkeys(f for f, _, _ in trip[1:]))
        quotes = ((*p.compare(seen), p) for p in pages.values())
        _, mark, page = max(quotes, key=lambda x: x[0])
        if mark is not None:
            row, other, pool = page.rows(mark, mark in seen)
        else:
            row = page.common.row
        scores = []
        for j in range(self.n):
            s = row.rate(j)
            age, check = 0.04 * sqrt(row.missed[j]), 0.0
            if mark is not None:
                s += (1 - row.survival[j]) * (pool.rate(j) - 0.5)
                check = warrant(row, other, j)
            scores.append(s + hypot(age, check))
        tie = _ties(scores)
        return tie[0] if len(tie) == 1 else self.rng.choice(tie)

    def step(self, x):
        if self.pending is not None:
            raise RuntimeError("Account for the previous command first")
        key = x[: self.v] + x[self.v + 1 :]
        path = suffix(self.past, key)
        if path:
            a = self.choose(key, path)
        else:
            self.last[key] = ()
            a = self.rng.randrange(self.n)
        self.pending = key, a
        return a

    def learn(self, y):
        if self.pending is None:
            raise RuntimeError("No outstanding command")
        self.past.append((*self.pending, y[self.v]))
        self.pending = None
