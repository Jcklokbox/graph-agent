"""What is one more observation worth for the next choice?

A small stationary companion to distinctions.py. Keep alternative question
trees alive, including questions with an unobserved branch. A sample can
change the value of more than one choice when several observations share
a payoff table. Evaluate that transfer without writing into real history.
"""

from dataclasses import dataclass
from functools import cache
from math import exp, lgamma, log

import numpy as np


@dataclass(frozen=True)
class Forecast:
    """Moments of the unknown success probabilities across candidate trees."""

    log_evidence: float
    mean: np.ndarray  # E[p(x,a)]
    joint: np.ndarray  # E[p(x,a) p(z,b)] for two *distinct* trials, possibly x=z and a=b

    def after(self, x, a, reward):
        """Posterior means for every future choice, conditional on one possible answer."""
        p = self.mean[x, a]
        both = self.joint[x, a]
        if reward == 1:
            return both / p
        if reward == 0:
            return (self.mean - both) / (1 - p)
        raise ValueError("Expected binary reward")

    def prediction_gains(self):
        """Expected drop in squared error of the whole payoff forecast, not the best action."""
        # Total variance: reduction from sampling i equals the variance of
        # each updated mean over the two answers, averaged over trial types j.
        p = self.mean
        covariance = self.joint - p[:, :, None, None] * p
        return (covariance**2).mean(axis=(2, 3)) / (p * (1 - p))

    def gains(self):
        """Value of one free query before a uniformly drawn future stimulus."""
        # Multiplying each posterior by the probability of its answer cancels
        # the denominator. The future action may differ between the two answers.
        yes = self.joint.max(axis=3)
        no = (self.mean - self.joint).max(axis=3)
        before = self.mean.max(axis=1).mean()
        gains = (yes + no).mean(axis=2) - before
        if np.any(gains < -1e-10):
            raise ArithmeticError("Ignoring the answer must remain an option")
        return np.maximum(0, gains)


def mixture(options):
    """Prior weight times evidence gives posterior weight, not a vote by tree count."""
    logs = [log(prior) + model.log_evidence for prior, model in options]
    largest = max(logs)
    scale = largest + log(sum(exp(v - largest) for v in logs))
    weighted = [(exp(v - scale), model) for v, (_, model) in zip(logs, options)]
    mean = sum(w * model.mean for w, model in weighted)
    joint = sum(w * model.joint for w, model in weighted)
    return Forecast(scale, mean, joint)


def beta(counts):
    """Evidence of an ordered binary string, mean and second moment after seeing it."""
    losses, wins = counts
    a, b = wins + 0.5, losses + 0.5
    log_evidence = lgamma(a) + lgamma(b) - lgamma(a + b) - 2 * lgamma(0.5)
    mean = a / (a + b)
    return log_evidence, mean, mean * (a + 1) / (a + b + 1)


def leaf(events, size):
    counts = [[0, 0], [0, 0]]
    for event in events:
        counts[int(event.action)][int(event.reward)] += 1
    # In a shared table even the two actions use the same unknown probability.
    log_p, p, square = beta(tuple(map(sum, zip(*counts))))
    shared = Forecast(log_p, np.full((size, 2), p), np.full((size, 2, size, 2), square))
    log_p, p, pp = beta(counts[0])
    log_q, q, qq = beta(counts[1])
    mean = np.broadcast_to([p, q], (size, 2))
    joint = np.broadcast_to(np.array([[pp, p * q], [p * q, qq]])[:, None, :], (size, 2, size, 2))
    return mixture([(0.5, shared), (0.5, Forecast(log_p + log_q, mean, joint))])


def split(left, right, goes_left):
    mean = np.where(goes_left[:, None], left.mean, right.mean)
    # Opposite sides have independent tables. Within a side keep its correlations.
    joint = mean[:, :, None, None] * mean[None, None, :, :]
    for mask, child in ((goes_left, left), (~goes_left, right)):
        indices = np.ix_(mask, [0, 1], mask, [0, 1])
        joint[indices] = child.joint[indices]
    return Forecast(left.log_evidence + right.log_evidence, mean, joint)


def forecast(history, stimuli, *, depth=2):
    """Finite prior: stop or ask a uniform unused question; at the limit always stop."""
    cases = np.asarray(stimuli)
    if cases.ndim != 2 or not len(cases) or depth < 0 or not np.isin(cases, (0, 1)).all():
        raise ValueError("Expected binary stimuli and a nonnegative depth")
    width = cases.shape[1]
    for e in history:
        if e.action not in (0, 1) or e.reward not in (0, 1) or len(e.origin) != width:
            raise ValueError("Incompatible attempt")
        if any(b not in (0, 1) for b in e.origin):
            raise ValueError("Non-binary observation")

    @cache
    def search(rows, available):
        stop = leaf((history[i] for i in rows), len(cases))
        if not available or width - len(available) >= depth:
            return stop
        options = [(0.5, stop)]
        for j in available:
            groups = [[], []]
            for i in rows:
                groups[int(history[i].origin[j])].append(i)
            rest = tuple(k for k in available if k != j)
            left, right = (search(tuple(group), rest) for group in groups)
            options.append((0.5 / len(available), split(left, right, cases[:, j] == 0)))
        return mixture(options)

    prediction = search(tuple(range(len(history))), tuple(range(width)))
    search.cache_clear()
    return prediction
