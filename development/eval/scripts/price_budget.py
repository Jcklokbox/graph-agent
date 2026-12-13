"""What does targeted sampling cost if the same menus remain available at test?

From development/: python -m eval.scripts.price_budget
Reconstruct saved histories; do not make new training choices. Both readouts are frozen.
"""

from itertools import product
from math import sqrt
from statistics import mean, stdev

import numpy as np
from eval.scripts.budget_probe import BLOCKS, BUDGETS, Record, schedule
from eval.scripts.inquiry_probe import CASES, MENUS, PRIMARY, expected_payoff, layout
from eval.scripts.read_discovery import ROOT, read
from research.distinctions import Attempt
from research.inquiry import forecast


def menu_payoff(predictions, truth):
    """Choose one of four (location, action) pairs, sharing a tie uniformly as in training."""
    values = predictions[MENUS].reshape(len(MENUS), 4)
    best = values >= values.max(axis=1, keepdims=True) - 1e-10
    rates = truth[MENUS].reshape(values.shape)
    return float(((best * rates).sum(axis=1) / best.sum(axis=1)).mean())


def reprice(row):
    """Replay only the selected observations. Check against the original single-stimulus evaluation."""
    truth = layout(512 + row.block)[0][row.world]
    tape = schedule(row.block)
    history = []
    for t, side, move in zip(range(row.samples), row.locations, row.actions, strict=True):
        x, a = tape.menus[t, int(side)], int(move)
        reward = int(tape.draws[t, x, a] < truth[x, a])
        history.append(Attempt(CASES[x], a, reward, ()))
    estimates = forecast(history, CASES).mean
    scores = expected_payoff(estimates, truth), np.mean((estimates - truth) ** 2)
    if sum(e.reward for e in history) != row.earned or not np.allclose(
        scores, (row.prospects, row.error), atol=1e-10, rtol=0
    ):
        raise ValueError("The reconstructed history no longer reproduces the saved result")
    return menu_payoff(estimates, truth)


def report(rows):
    policies = ("choice", "greedy")
    keys = set(product(BUDGETS, range(BLOCKS), PRIMARY, policies))
    selected = [r for r in rows if r.world in PRIMARY and r.policy in policies]
    table = {(r.samples, r.block, r.world, r.policy): r for r in selected}
    if set(table) != keys or len(selected) != len(keys):
        raise ValueError("Missing or repeated training history")

    def estimate(values):
        return f"{mean(values):+.5f} (SE {stdev(values) / sqrt(BLOCKS):.5f})"

    print("Decision-value sampling minus greedy. Actual training earnings plus H frozen test choices.")
    for n in BUDGETS:
        gaps = []
        for i in range(BLOCKS):
            worlds = []
            for w in PRIMARY:
                a, b = (table[n, i, w, p] for p in policies)
                worlds.append((a.earned - b.earned, a.prospects, b.prospects, reprice(a), reprice(b)))
            gaps.append(tuple(map(mean, zip(*worlds))))
        earned, one_a, one_b, free_a, free_b = zip(*gaps)
        print(f"Training: {n} samples, total difference {estimate(earned)}.")
        comparisons = []
        for label, left, right in (("assigned", one_a, one_b), ("free menu", free_a, free_b)):
            gains = [x - y for x, y in zip(left, right)]
            comparisons.append(gains)
            print(f"  {label}: {mean(left):.5f} vs {mean(right):.5f}, per test choice {estimate(gains)}.")
            for h in (n, 2 * n):
                total = [cost + h * gain for cost, gain in zip(earned, gains)]
                print(f"    H={h}: total {estimate(total)}.")
        print("  menu minus assigned advantage:", estimate([y - x for x, y in zip(*comparisons)]))


if __name__ == "__main__":
    with (ROOT / "budget.csv").open(newline="") as src:
        report(read(src, Record))
