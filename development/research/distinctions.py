"""What makes two attempts comparable? Fit a short description of their consequences.

This small, offline-refitted model is for diagnostics, not the installed Agent.
It receives binary sensors and two actions; consequences can be categorical.
An observation is never a label for which distinctions to make.
"""

from dataclasses import dataclass, replace
from functools import cache
from itertools import combinations
from math import comb, log2

import numpy as np

Bits = tuple[int, ...]
Counts = tuple[tuple[int, ...], tuple[int, ...]]  # one row per action


@dataclass(frozen=True, slots=True)
class Attempt:
    origin: Bits
    action: int
    reward: int
    destination: Bits


@dataclass(frozen=True, slots=True)
class Estimate:
    counts: Counts
    separate: bool

    def probabilities(self, action):
        counts = self.counts[action] if self.separate else tuple(map(sum, zip(*self.counts)))
        mass = sum(counts) + len(counts) / 2
        return tuple((n + 0.5) / mass for n in counts)


@dataclass(frozen=True, slots=True)
class Region:
    bits: float  # description length, not a posterior
    current: Estimate
    since: int | None = None  # first global trial included after a cut
    earlier: Estimate | None = None
    stationary_bits: float | None = None

    def locate(self, observation):
        return self


@dataclass(frozen=True, slots=True)
class Question:
    bits: float
    sensor: int
    children: tuple["Question | Region", "Question | Region"]
    unsplit_bits: float | None = None

    def locate(self, observation):
        return self.children[observation[self.sensor]].locate(observation)


def same_partitions(tree, history, x):
    """One equally priced explanation per leaf reachable by local sensor swaps.

    Supply the exact history of fit(..., fixed=False). Two questions giving
    the same answers (or exact opposites) on the rows reaching a node can
    be exchanged without moving any training row to a different leaf. Both
    sensors are constant within each child, so neither can be asked below.
    This is a witness search, not a proof of uniqueness if nothing differs.
    """
    if isinstance(tree, Region):
        yield tree
        return
    if tree.unsplit_bits is None:
        raise ValueError("Requires a tree with data-supported questions")
    j = tree.sensor
    options = {x[j]: (j, 0)}  # always revisit the original leaf first
    for k in range(len(x)):
        invert = history[0].origin[j] ^ history[0].origin[k]
        other = x[k] ^ invert
        if other != x[j] and all((e.origin[k] ^ invert) == e.origin[j] for e in history):
            options[other] = k, invert
            break  # all such questions lead to the same other subtree
    for branch, (sensor, invert) in options.items():
        rows = [e for e in history if e.origin[j] == branch]
        for child in same_partitions(tree.children[branch], rows, x):
            pair = list(tree.children)
            pair[branch] = child
            if invert:
                pair.reverse()
            yield replace(tree, sensor=sensor, children=tuple(pair))


def _lengths(rows, actions, labels, classes):
    """Prefix costs and last table. Only earlier answers count towards a forecast.

    With K categories the next occurrence of category c costs
    -log2((count[c]+1/2)/(total+K/2)). Pay one bit to say whether actions
    have separate distributions. The reverse order gives the same cost for
    the same counts, so the very same routine also prices suffixes.
    """
    counts = [[0] * classes, [0] * classes]
    totals = [0, 0]
    shared = separate = 0.0
    lengths = [1.0]
    for n, i in enumerate(rows):
        a, c = actions[i], labels[i]
        shared += log2((2 * n + classes) / (2 * (counts[0][c] + counts[1][c]) + 1))
        separate += log2((2 * totals[a] + classes) / (2 * counts[a][c] + 1))
        counts[a][c] += 1
        totals[a] += 1
        lengths.append(1 + min(shared, separate))
    return lengths, Estimate(tuple(map(tuple, counts)), separate < shared - 1e-10)


def _region(rows, actions, labels, classes, dated):
    """One stable table or two successive ones. Pay for the cut, not just the data."""
    prefix, table = _lengths(rows, actions, labels, classes)
    # One bit each for stop vs question and stationary vs dated.
    stable = Region(2 + prefix[-1], table)
    n = len(rows)
    if not dated or n < 2:
        return stable
    suffix, _ = _lengths(reversed(rows), actions, labels, classes)
    cost, k = min((prefix[k] + suffix[n - k], k) for k in range(1, n))
    bits = 2 + log2(n - 1) + cost
    if bits >= stable.bits - 1e-10:
        return stable
    _, earlier = _lengths(rows[:k], actions, labels, classes)
    _, current = _lengths(rows[k:], actions, labels, classes)
    return Region(bits, current, rows[k], earlier, stable.bits)


def fit(history, labels, classes, *, depth=2, dated=True, fixed=False, tabulated=False):
    """Return a shortest tree in the stated grammar, not a greedy sequence of tests.

    Each branch may ask a different next question. The fixed-subset control
    must use the same list of sensors in every branch, but can use all of them.
    Labels line up with real events; no held-out outcomes enter here.
    Optional tabulation changes the evaluation order, not the grammar.
    """
    if len(labels) != len(history) or classes < 1 or depth < 0:
        raise ValueError("Invalid training dimensions")
    if any(not 0 <= c < classes for c in labels):
        raise ValueError("A label is outside its alphabet")
    actions = [e.action for e in history]
    sensors = tuple(range(len(history[0].origin))) if history else ()
    if tabulated and not fixed and 0 < len(sensors) <= 8:
        from research.tabulation import tree as tabulated_tree

        return tabulated_tree(history, actions, labels, classes, depth, dated)
    all_rows = tuple(range(len(history)))

    @cache
    def leaf(rows):
        return _region(rows, actions, labels, classes, dated)

    def partition(rows, j):
        groups = [[], []]
        for i in rows:
            groups[history[i].origin[j]].append(i)
        return tuple(map(tuple, groups))

    @cache
    def search(rows, available):
        best = leaf(rows)
        if len(sensors) - len(available) >= depth:
            return best
        for j in available:
            left, right = partition(rows, j)
            if not left or not right:
                continue
            rest = tuple(k for k in available if k != j)
            children = search(left, rest), search(right, rest)
            bits = 1 + log2(len(available)) + sum(child.bits for child in children)
            if bits < best.bits - 1e-10:
                best = Question(bits, j, children, leaf(rows).bits)
        return best

    if not fixed:
        result = search(all_rows, sensors)
        search.cache_clear()
        leaf.cache_clear()
        return result

    def complete(rows, subset):
        if not subset:
            return leaf(rows)
        j = subset[0]
        children = tuple(complete(group, subset[1:]) for group in partition(rows, j))
        return Question(sum(node.bits for node in children), j, children)

    # Encode size and subset once, not separately at every internal node.
    options = []
    for size in range(len(sensors) + 1):
        header = log2(len(sensors) + 1) + log2(comb(len(sensors), size))
        for subset in combinations(sensors, size):
            tree = complete(all_rows, subset)
            options.append((header + tree.bits - 2**size, tree))
    bits, tree = min(options, key=lambda pair: pair[0])
    leaf.cache_clear()
    return replace(tree, bits=bits)


@dataclass(frozen=True, slots=True)
class Choice:
    action: int
    scores: tuple[float, float]
    model: Question | Region


class Distinctions:
    """Choose greedily from a fitted model, drawing only among exact ties."""

    def __init__(self, sensors, seed, *, depth=2, dated=True, fixed=False, tabulated=False):
        self.sensors = sensors
        self.rng = np.random.default_rng(seed)
        self.options = {"depth": depth, "dated": dated, "fixed": fixed, "tabulated": tabulated}
        self.history = []
        self.pending = self.last_decision = self._model = None

    def _bits(self, x):
        if len(x) != self.sensors + 1 or any(v not in (0, 1) for v in x[:-1]):
            raise ValueError("Expected binary sensors and a final reward channel")
        return tuple(map(int, x[:-1]))

    def model(self):
        if self._model is None:
            rewards = [e.reward for e in self.history]
            self._model = fit(self.history, rewards, 2, **self.options)
        return self._model

    def scores(self, origin):
        table = self.model().locate(origin).current
        return tuple(table.probabilities(a)[1] for a in (0, 1))

    def _pick(self, scores):
        return int(self.rng.integers(2)) if scores[0] == scores[1] else int(scores[1] > scores[0])

    def _decide(self, origin):
        scores = self.scores(origin)
        return Choice(self._pick(scores), scores, self.model())

    def step(self, x):
        if self.pending is not None:
            raise RuntimeError("Learn the previous consequence first")
        origin = self._bits(x)
        self.last_decision = self._decide(origin)
        self.pending = origin, self.last_decision.action
        return self.last_decision.action

    def learn(self, y):
        if self.pending is None:
            raise RuntimeError("No previous action")
        next_bits = self._bits(y)
        if y[-1] not in (0, 1):
            raise ValueError("Expected binary reward")
        origin, action = self.pending
        self.history.append(Attempt(origin, action, int(y[-1]), next_bits))
        self.pending = self._model = None
