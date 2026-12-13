"""An optional second evaluation order for the same tiny question trees.

The readable reference is distinctions.fit. Here a bit mask records which
sensors have been asked, and a pattern records their answers. This tabulates
every candidate region at once. Dense tables cost O(4**width), so this path
is restricted to at most eight sensors. No approximation or new prior.
"""

from math import log2

import numpy as np
from numba import njit
from research.distinctions import Question, _region


@njit(cache=True, boundscheck=True)
def add(counts, totals, costs, x, action, label, classes):
    """Price the new outcome before adding it. Columns: shared, separate."""
    n = totals[x, 0] + totals[x, 1]
    matches = counts[x, 0, label] + counts[x, 1, label]
    costs[x, 0] += log2((2 * n + classes) / (2 * matches + 1))
    costs[x, 1] += log2((2 * totals[x, action] + classes) / (2 * counts[x, action, label] + 1))
    totals[x, action] += 1
    counts[x, action, label] += 1


@njit(cache=True, boundscheck=True)
def prices(words, actions, labels, classes, mask, states, dated):
    """Scan all regions for one question set, once forward and once backward."""
    counts = np.zeros((states, 2, classes), dtype=np.int64)
    totals = np.zeros((states, 2), dtype=np.int64)
    costs = np.zeros((states, 2))
    prefix = np.empty(len(words))
    for i in range(len(words)):
        x = words[i] & mask
        prefix[i] = 1 + min(costs[x, 0], costs[x, 1])
        add(counts, totals, costs, x, actions[i], labels[i], classes)

    visits = totals[:, 0] + totals[:, 1]
    stop = 2 + (1 + np.minimum(costs[:, 0], costs[:, 1]))
    if not dated:
        return visits, stop

    counts.fill(0)
    totals.fill(0)
    costs.fill(0)
    cuts = np.full(states, np.inf)
    for i in range(len(words) - 1, -1, -1):
        x = words[i] & mask
        add(counts, totals, costs, x, actions[i], labels[i], classes)
        if totals[x, 0] + totals[x, 1] < visits[x]:
            suffix = 1 + min(costs[x, 0], costs[x, 1])
            cuts[x] = min(cuts[x], prefix[i] + suffix)
    for x in range(states):
        if visits[x] > 1:
            dated_cost = 2 + log2(visits[x] - 1) + cuts[x]
            if dated_cost < stop[x] - 1e-10:
                stop[x] = dated_cost
    return visits, stop


@njit(cache=True, boundscheck=True)
def solve(width, words, actions, labels, classes, depth, dated):
    """Children have larger masks. Visit them first; retain the reference tie order."""
    states = 1 << width
    visits = np.zeros((states, states), dtype=np.int64)
    stop = np.zeros((states, states))
    best = np.zeros((states, states))
    ask = np.full((states, states), -1, dtype=np.int64)
    for mask in range(states - 1, -1, -1):
        used = 0
        for j in range(width):
            used += (mask >> j) & 1
        if used > depth:
            continue
        visits[mask], stop[mask] = prices(words, actions, labels, classes, mask, states, dated)
        best[mask] = stop[mask]
        if used == depth or used == width:
            continue
        cost = 1 + log2(width - used)
        for x in range(states):
            if not visits[mask, x]:
                continue
            for j in range(width):
                bit = 1 << j
                child = mask | bit
                if mask & bit or not visits[child, x] or not visits[child, x | bit]:
                    continue
                candidate = cost + (best[child, x] + best[child, x | bit])
                if candidate < best[mask, x] - 1e-10:
                    ask[mask, x] = j
                    best[mask, x] = candidate
    return stop, best, ask


def tree(history, actions, labels, classes, depth, dated):
    bits = np.asarray([e.origin for e in history])
    if bits.ndim != 2 or not 1 <= bits.shape[1] <= 8 or not np.isin(bits, (0, 1)).all():
        raise ValueError("Tabulation requires one to eight binary sensors")
    if any(a not in (0, 1) for a in actions) or any(int(c) != c or not 0 <= c < classes for c in labels):
        raise ValueError("Invalid action or outcome")
    width = bits.shape[1]
    actions, labels = tuple(map(int, actions)), tuple(map(int, labels))
    words = bits.astype(np.int64) @ (1 << np.arange(width))
    stop, best, ask = solve(
        width,
        words,
        np.asarray(actions, dtype=np.int64),
        np.asarray(labels, dtype=np.int64),
        classes,
        depth,
        dated,
    )

    def build(mask, x):
        j = int(ask[mask, x])
        if j == -1:
            # Always recover the date and counts with the reference arithmetic.
            rows = tuple(map(int, np.flatnonzero((words & mask) == x)))
            result = _region(rows, actions, labels, classes, dated)
            if abs(result.bits - stop[mask, x]) > 1e-8:
                raise ArithmeticError("Inconsistent region price")
            return result
        bit = 1 << j
        children = build(mask | bit, x), build(mask | bit, x | bit)
        return Question(float(best[mask, x]), j, children, float(stop[mask, x]))

    return build(0, 0)
