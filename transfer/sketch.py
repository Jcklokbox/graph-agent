"""An ordinary table with the same return-key and two-way split opportunities.

No action-dependent map, reusable links, learned payout alignment, passive
forecast competition or sensor ensemble. Deliberately exploit the possibility
that one unusual payment stands out among a trip's ordinary receipts.
"""
from collections import deque
from math import sqrt
from random import Random

from graph_agent.revisit import _ties
from graph_agent.routes import suffix
from transfer.facets import CUTS, READING, independent


class Row:
    """Ridge fit to payments centered at 0.5, one coefficient per command."""
    def __init__(self, n):
        self.count = [0] * n
        self.sum = [0.] * n
        self.last = [0] * n
        self.t = 0
        self.total = self.fit = 0.

    def observe(self, a, reward):
        change = reward - .5
        self.t += 1
        self.total += change
        self.fit -= self.sum[a] ** 2 / (self.count[a] + 1)
        self.count[a] += 1
        self.sum[a] += change
        self.last[a] = self.t
        self.fit += self.sum[a] ** 2 / (self.count[a] + 1)

    @property
    def passive(self):
        return self.total ** 2 / (1 + self.t)

    def scores(self):
        age = [self.t - t for t in self.last]
        return tuple(.95 ** missed * w / (n + 1) + .04 * sqrt(missed)
                     for missed, w, n in zip(age, self.sum, self.count, strict=True))


class Page:
    def __init__(self, n, row):
        self.row = row
        self.all = row(n)
        self.groups = {}
        self.words = {}
        self.old = {}

    def compare(self, a, reward, words, bit):
        self.all.observe(a, reward)
        score, picked = 0., self.all
        active, passive = self.all.fit, self.all.passive
        self.words.update(dict.fromkeys(words))
        here = dict.fromkeys(words)
        if bit is not None:
            if bit:
                here[READING] = None
            for word in self.words:
                pair = (int(word in here), bit)
                here.update(dict.fromkeys((word, cut) for cut in CUTS if pair in cut))
        for key in self.old:
            if key not in self.groups:
                self.groups[key] = (self.row(len(self.all.count)), self.row(len(self.all.count)))
        for key, rows in self.groups.items():
            rows[key in self.old].observe(a, reward)
            x, y = rows
            # Does the two-way breakdown explain more than commands alone
            # or grouping without commands? No look-elsewhere correction.
            gain = x.fit + y.fit - max(self.all.fit, x.passive + y.passive)
            passive = max(passive, x.passive + y.passive)
            active = max(active, x.fit + y.fit)
            if gain > score + 1e-12:
                score, picked = gain, rows[key in here]
        self.old = here
        self.advantage = active - passive
        return picked.scores()


class Sketch:
    """One approximate receipt per repeated word. The table pays for its own prefix."""
    def __init__(self, n_inputs, n_actions, value_index, seed=0):
        self.k, self.v = n_actions, value_index
        self.prefix = []
        self.pending = self.drop = None
        self.pages = {}
        self.rng = Random(seed)
        self.trail = deque(maxlen=32)
        self.events = 0

    @staticmethod
    def price(trip):
        return max((r for _, _, r in trip), key=lambda r: abs(r - .5))

    row = Row
    page = Page
    slots = 1

    def prices(self, path):
        return (self.price(path),)

    select = staticmethod(independent)
    attempts = (64,)

    def key(self, raw):
        k = self.drop
        if k is None:
            return raw, None
        return raw[:k] + raw[k + 1:], raw[k]

    def read(self, raw):
        key, bit = self.key(raw)
        path = suffix(self.trail, key)
        for j in range(self.slots):
            if (key,j) not in self.pages:
                self.pages[key,j] = self.page(self.k,self.row)
            if not path:
                self.pages[key,j].old = {READING: None} if bit else {}
        if not path:
            return key, (0.,) * self.k
        words = tuple(dict.fromkeys(f for f, _, _ in path[1:]))
        quotes = [self.pages[key,j].compare(path[0][1], bill, words, bit)
                  for j,bill in enumerate(self.prices(path))]
        slot = max(range(self.slots), key=lambda j:self.pages[key,j].advantage)
        return key, quotes[slot]

    def step(self, x):
        if self.pending is not None:
            raise RuntimeError("Unpaid choice")
        raw = x[:self.v] + x[self.v+1:]
        key, scores = self.read(raw)
        ties = _ties(scores)
        a = ties[0] if len(ties) == 1 else self.rng.choice(ties)
        self.pending = raw, key, a
        return a

    def learn(self, y):
        raw, key, a = self.pending
        self.trail.append((key, a, y[self.v]))
        self.events += 1
        self.pending = None
        if self.prefix is None:
            return
        self.prefix.append((raw, a, y[self.v]))
        if len(self.prefix) in self.attempts:
            self.inspection = len(self.prefix)
            self.drop = self.select([w for w, _, _ in self.prefix])
            if self.drop is None and len(self.prefix) < self.attempts[-1]:
                return
            if self.drop is not None:
                self.trail.clear()
                self.pages.clear()
                for w, command, r in self.prefix:
                    self.trail.append((self.read(w)[0], command, r))
            self.prefix = None


class Total(Sketch):
    @staticmethod
    def price(trip):
        return max(0., min(1., .5 + sum(r - .5 for _, _, r in trip)))
