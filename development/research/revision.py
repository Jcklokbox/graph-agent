"""Can the same failed expectation warrant persistence, a switch, or a distinction?

A deliberately small, one-step alternative, not a new Graph Agent default.
Each expert predicts a binary consequence, separately for the action actually
tried. A better *prediction before the observation* earns more weight. Neither
the rule names nor their weights are claims about the cause of an outcome.
"""

from collections import deque
from dataclasses import dataclass
from math import exp, log

import numpy as np


@dataclass(frozen=True, slots=True)
class Forecast:
    """What one expert knew at decision time, before any new outcome."""

    rule: str
    weight: float
    counts: tuple[tuple[int, int], ...]  # (failures, successes) for each action
    probabilities: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class Choice:
    action: int
    probabilities: tuple[float, ...]
    experts: tuple[Forecast, ...]


class Rule:
    """A proposal for which past observations count as the same situation."""

    def __init__(self, name, features=(), *, window=None):
        self.name = name
        self.features = features
        self.tables = {}
        self.recent = deque(maxlen=window) if window else None

    def key(self, bits):
        return tuple(bits[i] for i in self.features)

    def forecast(self, bits, weight):
        table = self.tables.get(self.key(bits), ((0, 0), (0, 0)))
        counts = tuple(tuple(row) for row in table)
        # Jeffreys prior for two independent Bernoulli payoff probabilities.
        p = tuple((wins + 0.5) / (losses + wins + 1) for losses, wins in counts)
        return Forecast(self.name, weight, counts, p)

    def record(self, bits, action, reward):
        key = self.key(bits)
        if self.recent is not None:
            if len(self.recent) == self.recent.maxlen:
                old, move, result = self.recent.popleft()
                self.tables[old][move][result] -= 1
            self.recent.append((key, action, reward))
        table = self.tables.setdefault(key, [[0, 0], [0, 0]])
        table[action][reward] += 1


class Revision:
    """Competing predictions, not a detector with access to true change points.

    Input: anonymous binary features, then the preceding binary payoff.
    An expert conditions on one feature, all features, no features, or
    only the last eight trials. Give equal initial mass to each family,
    dividing the single-feature family's mass over its members.
    """

    def __init__(self, sensors, seed, families=("pool", "recent", "cue")):
        self.rules, self.log_weight = [], []
        for family in families:
            if family == "pool":
                members = [Rule("pool")]
            elif family == "recent":
                members = [Rule("recent", window=8)]
            elif family == "cue":
                members = [Rule(f"sensor {j}", (j,)) for j in range(sensors)]
            elif family == "table":
                members = [Rule("table", tuple(range(sensors)))]
            else:
                raise ValueError(f"Unknown expert family: {family}")
            self.rules.extend(members)
            self.log_weight.extend([-log(len(members))] * len(members))
        self.rng = np.random.default_rng(seed)
        self.pending = None
        self.last_decision = None

    def step(self, x):
        if self.pending is not None:
            raise RuntimeError("Learn the previous consequence first")
        bits = tuple(int(value > 0.5) for value in x[:-1])
        offset = max(self.log_weight)
        weights = [exp(log_w - offset) for log_w in self.log_weight]
        total = sum(weights)
        forecasts = tuple(rule.forecast(bits, w / total) for rule, w in zip(self.rules, weights))
        p = tuple(sum(f.weight * f.probabilities[a] for f in forecasts) for a in (0, 1))
        action = int(self.rng.integers(2)) if p[0] == p[1] else int(p[1] > p[0])
        self.last_decision = Choice(action, p, forecasts)
        self.pending = bits, self.last_decision
        return action

    def learn(self, y):
        if self.pending is None:
            raise RuntimeError("No decision to learn from")
        if y[-1] not in (0, 1):
            raise ValueError("The door prototype only handles binary rewards")
        reward = int(y[-1])
        bits, choice = self.pending
        for j, (rule, forecast) in enumerate(zip(self.rules, choice.experts)):
            p = forecast.probabilities[choice.action]
            self.log_weight[j] += log(p if reward else 1.0 - p)
            rule.record(bits, choice.action, reward)
        self.pending = None
