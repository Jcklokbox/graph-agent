"""Simple competitors. Only the development sweep selects settings; none are chosen per case."""

from collections import defaultdict
from functools import partial
from math import sqrt
from random import Random
from statistics import mean

from revisit.pilot import Periodic, life, play


class Means:
    """One real observation per step; no inputs beyond outcomes and exact frames."""

    def __init__(self, seed, decay=0.97, bonus=None):
        self.rng = Random(seed)
        self.decay, self.bonus = decay, bonus
        self.frames = {}

    def step(self, x):
        self.row = self.frames.setdefault(x[:-1], [[0.0, 0.0, 0] for _ in range(2)])
        if self.bonus is None:
            p, q = (self.rng.betavariate(0.5 + w, 0.5 + l) for w, l, _ in self.row)
        else:
            p, q = ((w + 0.5) / (w + l + 1) + self.bonus * sqrt(age) for w, l, age in self.row)
        self.action = self.rng.randrange(2) if p == q else int(q > p)
        return self.action

    def learn(self, y):
        for row in self.row:
            row[0] *= self.decay
            row[1] *= self.decay
            row[2] += 1
        self.row[self.action][1 - y[-1]] += 1
        self.row[self.action][2] = 0


class Regular:
    """Per-frame variant of the pilot's periodic notebook."""

    def __init__(self, seed, period=12, window=8):
        rng = Random(seed)
        self.frames = defaultdict(lambda: Periodic(rng.getrandbits(64), period, window))

    def step(self, x):
        self.row = self.frames[x[:-1]]
        return self.row.step(x)

    def learn(self, y):
        self.row.learn(y)


def grid():
    for k in (6, 12, 18, 24, 36):
        for w in (4, 8, 16, 32):
            yield "regular", (k, w), partial(Regular, period=k, window=w)
    for decay in (0.90, 0.95, 0.97, 0.985, 0.995, 1.0):
        yield "discount", (decay,), partial(Means, decay=decay)
        for bonus in (0.01, 0.02, 0.04, 0.08, 0.16):
            yield "bonus", (decay, bonus), partial(Means, decay=decay, bonus=bonus)


def sweep():
    tapes = [life(i) for i in range(256)]
    groups = defaultdict(list)
    for kind, args, actor in grid():
        rows = [tuple(play(actor, tape, change)[0] for change in (False, True)) for tape in tapes]
        slots = tuple(map(mean, zip(*rows)))
        groups[kind].append((mean(slots), args, slots))
    for k, entries in groups.items():
        for score, args, (s, c) in sorted(entries, reverse=True):
            print(f"{k:>10} {args!s:>16} {score:.6f}  {s:.6f}  {c:.6f}")


if __name__ == "__main__":
    sweep()


class Focused(Means):
    """Keep about 32 trials of active experience; thin only missed evidence quickly."""

    def __init__(self, seed):
        super().__init__(seed, decay=0.95, bonus=0.04)

    def learn(self, y):
        for a, row in enumerate(self.row):
            keep = min(1.0, 32 / (sum(row[:2]) + 1)) if a == self.action else self.decay
            row[0] *= keep
            row[1] *= keep
            row[2] += 1
        self.row[self.action][1 - y[-1]] += 1
        self.row[self.action][2] = 0


class Pick:
    """Follow the notebook with best predictive record. All learn from the paid action."""

    def __init__(self, seed, bits=True):
        self.books = [Focused(seed) for _ in range(5 if bits else 2)]
        self.losses = [0.0] * len(self.books)

    def step(self, x):
        keys = [(), x[:-1], *((z,) for z in x[:-1])]
        choices = [book.step((*key, x[-1])) for key, book in zip(keys, self.books)]
        winner = self.losses.index(min(self.losses))
        self.action = choices[winner]
        return self.action

    def learn(self, y):
        from math import log

        for i, book in enumerate(self.books):
            book.action = self.action
            w, l, _ = book.row[self.action]
            self.losses[i] -= log(((w if y[-1] else l) + 0.5) / (w + l + 1))
            book.learn(y)


class RecallPad:
    """Choose one of several cheap keys by its lifetime score in this frame."""

    def __init__(self, seed):
        self.rng = Random(seed)
        self.store = {}
        self.last = {}
        self.questions = [(i, b, j) for i in range(3) for b in (0, 1) for j in range(3) if i != j]
        self.evidence = {}

    def step(self, x):
        self.frame = f = x[:3]
        keys = [(), f, *f, *((f, self.last.get((i, b), (None,) * 3)[j]) for i, b, j in self.questions)]
        self.rows = [
            self.store.setdefault((k, z), [[0.0, 0.0, 0], [0.0, 0.0, 0]]) for k, z in enumerate(keys)
        ]
        self.loss = self.evidence.setdefault(f, [0.0] * len(keys))
        row = self.rows[self.loss.index(min(self.loss))]
        p, q = [(w + 0.5) / (n + 1.0) + 0.04 * sqrt(k) for w, n, k in row]
        self.a = self.rng.randrange(2) if p == q else int(q > p)
        return self.a

    def learn(self, y):
        from math import log

        a, r = self.a, y[-1]
        for j, row in enumerate(self.rows):
            w, n, k = row[a]
            self.loss[j] -= log(((w if r else n - w) + 0.5) / (n + 1))
            keep = min(1.0, 32 / (n + 1))
            row[a] = [keep * w + r, keep * n + 1.0, 0]
            w, n, k = row[1 - a]
            row[1 - a] = [0.95 * w, 0.95 * n, k + 1]
        for i, v in enumerate(self.frame):
            self.last[i, v] = self.frame


class Transitions:
    """Previous choice -> two counts. No current-bit or history model selection.

    Consider the two states "previous action was 0 or 1 here". Using
    action j moves to state j. Solve for the discounted continuation
    value difference, including the same local neglect bonus.
    """

    def __init__(self, seed, discount=0.75):
        self.rng = Random(seed)
        self.sites = {}
        self.discount = discount

    def _carry(self, aa, ab, ba, bb):
        # q_ij = value now, d = V(1) - V(0). For each combination
        # of greedy choices, solve d = max_j(q_1j + gamma V(j)) -
        # max_j(q_0j + gamma V(j)), then check self-consistency.
        g = self.discount
        for d in (ba - aa, bb - ab, (ba - ab) / (1 + g), (bb - aa) / (1 - g)):
            if abs(d - (max(ba, bb + g * d) - max(aa, ab + g * d))) < 1e-10:
                return g * d
        raise ArithmeticError("No consistent transition values")

    def step(self, x):
        self.frame = x[:-1]
        if self.frame not in self.sites:
            self.sites[self.frame] = [None, [[[0.0, 0.0, 0] for _ in range(2)] for _ in range(2)]]
        previous, rows = self.sites[self.frame]
        if previous is None:
            self.action = self.rng.randrange(2)
        else:
            q = [[(w + 0.5) / (n + 1) + 0.04 * sqrt(k) for w, n, k in row] for row in rows]
            margin = q[previous][1] - q[previous][0] + self._carry(*q[0], *q[1])
            self.action = self.rng.randrange(2) if abs(margin) < 1e-12 else int(margin > 0)
        return self.action

    def learn(self, y):
        previous, rows = self.sites[self.frame]
        a = self.action
        if previous is not None:
            row = rows[previous]
            w, n, _ = row[a]
            keep = min(1.0, 32 / (n + 1))
            row[a] = [w * keep + y[-1], n * keep + 1, 0]
            w, n, k = row[1 - a]
            row[1 - a] = [w * 0.95, n * 0.95, k + 1]
        self.sites[self.frame][0] = a


class SplitBook:
    """Use all sensor projections or let each action select its own cheap key."""

    def __init__(self, seed, all_keys=False, shared=False):
        self.rng = Random(seed)
        self.store = {}
        self.keys = [(), (0, 1, 2), (0,), (1,), (2,)] + ([(0, 1), (0, 2), (1, 2)] if all_keys else [])
        self.losses = [[0.0] * len(self.keys) for _ in (0, 1)]
        if shared:
            self.losses[1] = self.losses[0]

    def step(self, x):
        self.rows = [
            self.store.setdefault((i, tuple(x[j] for j in k)), [[0.0, 0.0, 0], [0.0, 0.0, 0]])
            for i, k in enumerate(self.keys)
        ]
        values = []
        for a, l in enumerate(self.losses):
            w, n, k = self.rows[l.index(min(l))][a]
            values.append((w + 0.5) / (n + 1.0) + 0.04 * sqrt(k))
        p, q = values
        self.a = self.rng.randrange(2) if p == q else int(q > p)
        return self.a

    def learn(self, y):
        from math import log

        a, r = self.a, y[-1]
        for j, row in enumerate(self.rows):
            w, n, k = row[a]
            self.losses[a][j] -= log(((w if r else n - w) + 0.5) / (n + 1))
            keep = min(1.0, 32 / (n + 1))
            row[a] = [keep * w + r, keep * n + 1.0, 0]
            w, n, k = row[1 - a]
            row[1 - a] = [0.95 * w, 0.95 * n, k + 1]
