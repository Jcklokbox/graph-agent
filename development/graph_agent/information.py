"""Decision value of a repeated observation, and soft posterior mixtures (§6.4)."""

from math import lgamma

import numpy as np


def log_marginal(count, prior):
    """Likelihood of one specified sequence under a symmetric Dirichlet."""
    return sum(lgamma(float(x) + prior) - lgamma(prior) for x in count) - (
        lgamma(float(np.sum(count)) + len(count) * prior) - lgamma(len(count) * prior)
    )


def model_log_odds(whole, part, prior, log_odds):
    outside = np.maximum(0.0, whole - part)
    return log_odds + log_marginal(part, prior) + log_marginal(outside, prior) - log_marginal(whole, prior)


def mixed_atoms(p0, a0, part, amounts, centers, odds):
    """Real-valued posterior predictive law with known representative amounts."""
    k = len(centers)
    prior = 1.0 / k
    lam = 1.0 / (1.0 + np.exp(-np.clip(odds, -30.0, 30.0)))
    p1 = (part + prior) / (1.0 + part.sum())
    a1 = (amounts + prior * centers) / (part + prior)
    p = (1.0 - lam) * p0 + lam * p1
    a = ((1.0 - lam) * p0 * a0 + lam * p1 * a1) / p
    return p, a


def posterior_option(q, reach, whole, part, amounts, centers, log_odds, *, whole_amounts=None):
    """Single future decision, with H0 pooled and H1 onset-specific.

    q includes the current pooled mean of this successor. A sample from this
    successor updates H1, including its posterior weight. No claiming the
    mean shift itself as information. Units are value per repeated occasion.
    """
    if np.ptp(reach) < 1e-12:
        return 0.0
    k = len(centers)
    prior = 1.0 / k
    odds = model_log_odds(whole, part, prior, log_odds)
    odds = float(np.clip(odds, -30, 30))
    lam = 1.0 / (1.0 + np.exp(-odds))
    p0 = (whole + prior) / (1.0 + whole.sum())
    p1 = (part + prior) / (1.0 + part.sum())
    # H0 only uses the existing q and stays pooled; H1 shifts this single
    # destination's return by the change in immediate reward mean.
    mu0 = (
        p0 @ centers
        if whole_amounts is None
        else float((whole_amounts + prior * centers).sum() / (1.0 + whole.sum()))
    )
    reps = (amounts + prior * centers) / (part + prior)
    arg = lam * p1[:, None]
    mass = (1.0 - lam) * p0 + lam * p1
    mu1 = (p1 @ reps * (1.0 + part.sum()) + reps) / (2.0 + part.sum())
    joint = mass[:, None] * q[None, :] + arg * (mu1 - mu0)[:, None] * reach[None, :]
    # Compare the same fully marginal future opportunity, with and without
    # observing its atom; arbitrary posterior mean changes cancel.
    return max(0.0, float(joint.max(axis=1).sum() - joint.sum(axis=0).max()))


def repeated_option(memory, fixed, operator, rule, features, onsets):
    """Prefer, rather than add, the best repeated information opportunity (§6.4)."""
    from .partitions import information_features

    age = 1.0 + memory._mode_steps
    horizon = float(np.sum(age / (age + memory.info_age)))
    result = np.zeros(memory.A)
    for counts, sums, freq, paired, cue in information_features(memory, features, onsets):
        for c in np.flatnonzero(memory.control_mass > 0.0):
            if rule.credited[c].any():
                if not paired or not ((rule.feature[c] == cue) & rule.credited[c]).any():
                    continue
            reach = operator[:, c]
            if np.ptp(reach) < 1e-12:
                continue
            value = posterior_option(
                fixed,
                reach,
                memory.type_count[c],
                counts[c],
                sums[c],
                memory.center,
                -np.log(len(memory.anchors)),
                whole_amounts=memory.type_sum[c],
            )
            result = np.maximum(result, (reach - reach.min()) * (horizon * freq * value))
    return result
