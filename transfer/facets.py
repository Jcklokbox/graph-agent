"""On return, a remaining reading can matter without defining a new place.

A paid departure and its return are separate events. The saved reading
belongs to the old departure, not to the return that finally prices it.
"""
from collections import Counter
from itertools import combinations, product
from math import log

from graph_agent.routes import Ledger, log_marginal
from transfer.geometry import Geometry


def factor_scores(words):
    """Does the bit need a separate predictor for every other sensor word?

    Compare two encodings of the actually observed binary outcomes. The
    pooled model pays for one unknown rate. The alternative pays for one
    per distinct remaining word. This judges compressibility, NOT value.
    """
    for k in range(len(words[0])):
        totals = Counter(w[:k] + w[k + 1:] for w in words)
        wins = Counter(w[:k] + w[k + 1:] for w in words if w[k])
        separate = sum(log_marginal(wins[x], n) for x, n in totals.items())
        yield log_marginal(sum(wins.values()), len(words)) - separate


def independent(words):
    scores = list(factor_scores(words))
    peak = max(scores)
    if peak <= log(len(scores)) or scores.count(peak) != 1:
        return None
    k = scores.index(peak)
    # A constant costs no return links. Avoid revising a working account.
    return k if len({x[k] for x in words}) > 1 else None


def cuts():
    """All two-way partitions of two binary readings that actually use both.

    Keep one orientation by putting (0,0) on the other side. The two
    main effects already have accounts. No named sensor or preferred
    truth table; changing either sensor's polarity only relabels the set.
    """
    def uses_first(subset):
        return any(((0, i) in subset) != ((1, i) in subset) for i in (0, 1))

    cells = tuple(product((0, 1), repeat=2))
    for size in range(1, len(cells)):
        for chosen in combinations(cells[1:], size):
            if uses_first(chosen) and uses_first(tuple((b, a) for a, b in chosen)):
                yield chosen


CUTS = tuple(cuts())
READING = ("reading",)


class Facets(Ledger):
    """Use the existing paid-vs-passive forecasting contest unchanged."""
    def __init__(self, n, combine):
        super().__init__(n)
        self.combine = combine
        self.alphabet = {}
        self.reading = self.departure = None

    def arrive(self, bit):
        self.departure, self.reading = self.reading, bit

    def decorate(self, bit):
        marks = list(self.previous)
        if bit:
            marks.append(READING)
        if self.combine:
            for word in self.alphabet:
                cell = (int(word in self.previous), bit)
                for cut in CUTS:
                    if cell in cut:
                        marks.append(("pair", word, cut))
        return tuple(marks)

    def close(self, path, retention):
        self.previous = self.decorate(self.departure)
        # Ledger records the chosen command and actual prices, then
        # replaces previous with the ordinary markers of the new path.
        super().close(path, retention)
        self.alphabet.update(dict.fromkeys(self.previous))

    def conditional(self, price, average):
        plain = self.previous
        try:
            self.previous = self.decorate(self.reading)
            return super().conditional(price, average)
        finally:
            self.previous = plain


class Compressed(Geometry):
    """Ablation: choose the return key, but discard the residual reading."""
    select = staticmethod(independent)


class Marginal(Compressed):
    """Keep the current reading and prior events as separate challengers."""
    combine = False

    def act(self, x):
        y = self.transform(x)
        if self.drop is not None:
            f = self.model._frame(y)
            if f not in self.model.trips:
                self.model.trips[f] = Facets(self.args[1], self.combine)
            k = self.drop + (self.drop >= self.v)
            self.model.trips[f].arrive(x[k])
        return self.model.step(y)


class Combined(Marginal):
    """Any two-way partition of the current bit and one prior event."""
    combine = True
