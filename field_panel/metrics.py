"""Transparent seven-check decision rule. No ranking by a weighted index."""

from math import comb
from statistics import mean, stdev

from field_panel.worlds import BUNDLES, FAIR, HORIZON, TASKS


def interval(xs):
    if len(xs) != BUNDLES:
        raise ValueError("Need the entire cohort")
    center = mean(xs)
    half = 2.201 * stdev(xs) / BUNDLES**0.5
    return center, center - half, center + half


def sign_test(xs):
    n = sum(v != 0 for v in xs)
    wins = sum(v > 0 for v in xs)
    return sum(comb(n, k) for k in range(wins, n + 1)) / 2**n


def holm(probs):
    order = sorted(probs, key=probs.get)
    running = 0.0
    result = {}
    for i, k in enumerate(order):
        running = max(running, probs[k] * (len(order) - i))
        result[k] = min(1.0, running)
    return result


def skill(blocks, task):
    a, b, n, first, d = [], [], [], [], []
    for z in blocks:
        live, null = z[task, "live"], z[task, "null"]
        if live["before"] != null["before"] or live["total"] != null["total"]:
            raise ValueError("Unmatched opportunity")
        size = live["total"]
        a.append(live["before"] / 16)
        b.append(live["hit"] / size)
        first.append(live["first"])
        n.append(null["hit"] / size)
        d.append((live["respond"] - null["respond"]) / size)
    return {
        "a": mean(a),
        "b": mean(b),
        "n": mean(n),
        "first": mean(first),
        "contrast": mean(d),
        "wins": sum(x > 0 for x in d),
        "ties": sum(x == 0 for x in d),
        "p": sign_test(d),
        "b95": interval(b),
    }


def decisions(scores):
    adjusted = holm({k: r["p"] for k, r in scores.items()})
    for k, r in scores.items():
        guard = 0.40 <= r["n"] <= 0.60 if k in FAIR else r["n"] >= 0.70
        checks = {
            "A": r["a"] >= 0.70,
            "B": r["b"] >= 0.70,
            "N": guard,
            "D": r["contrast"] >= 0.15,
            "S": adjusted[k] <= 0.05,
        }
        r.update(
            adjusted=adjusted[k],
            failed=[label for label, ok in checks.items() if not ok],
            passed=all(checks.values()),
        )


def summary(blocks):
    if len(blocks) != BUNDLES:
        raise ValueError("Incomplete panel")
    scores = {task: skill(blocks, task) for task in TASKS}
    decisions(scores)
    earned = [100 * sum(r["rewards"].count("1") for r in z.values()) / (15 * HORIZON) for z in blocks]
    expected = [100 * sum(r["expected"] for r in z.values()) / (15 * HORIZON) for z in blocks]
    cost = [(z["noise", "static"]["hit"] - z["noise", "live"]["hit"]) / 64 for z in blocks]
    return {
        "rewards": interval(earned),
        "observations": earned,
        "expected": interval(expected),
        "coverage": sum(r["passed"] for r in scores.values()),
        "scores": scores,
        "distractor": interval(cost),
        "split": sum(r["split"] for z in blocks for r in z.values()),
        "compared": sum(r["compared"] for z in blocks for r in z.values()),
    }
