"""Which cues split the arrival's payoff law? See specification §§5.4 and 6.

Selection compares a pooled, one-feature and three-group model with the
same real support. Fitting and reading are separate: only RewardMemory
publishes the selected statistics. Planning never changes them.
"""

from typing import NamedTuple

import numpy as np
from numba import njit


class Split(NamedTuple):
    cue: int
    moderator: int
    lag: int
    support: np.ndarray
    gain: np.ndarray
    slot: int


def moderators(memory, *, require_absence=False):
    """Common sensory screen. Offers additionally need a witnessed absence."""
    allowed = np.ones(memory.J, bool)
    allowed[memory.slots[memory.slots >= 0]] = False
    baseline = (memory.context_x + 0.5) / (1.0 + memory.context_t)
    for slot, cue in enumerate(memory.anchors):
        if cue < 0 or not allowed[cue]:
            continue
        rate = (memory.pair_on[slot] + 0.5) / (1.0 + memory.anchor_n[slot])
        eligible = allowed & (rate > baseline) & (memory.assoc[slot] > np.log1p(memory.J))
        eligible[cue] = False
        if require_absence:
            eligible &= rate < 1.0 - 0.5 / (1.0 + memory.anchor_n[slot])
        yield slot, cue, eligible, baseline, rate


def joint_basis(memory):
    """Candidate order also defines which equal-scoring explanation survives."""
    keep = np.ones(memory.J, bool)
    keep[memory.slots[memory.slots >= 0]] = False
    unary = np.flatnonzero(np.tile(keep, memory.L))
    pairs, keys = [], []
    for slot, cue, eligible, _, _ in moderators(memory):
        for m in np.flatnonzero(eligible):
            for lag in range(memory.L):
                pairs.append((lag * memory.J + cue, lag * memory.J + m))
                keys.append((cue, m, lag, slot))
    return unary, pairs, keys


@njit(cache=True)
def select(feat, phase, y, code, unary, pairs, C, B, gamma, norm):
    """Compare complete partitions on one support window, grouped by arrival."""
    pooled = np.zeros((C, B), np.int64)
    uon = np.zeros((C, len(unary), B), np.int64)
    pn = np.zeros((C, len(pairs), 3, B), np.int64)
    ps = np.zeros((C, len(pairs), 3, B))
    for i in range(len(y)):
        c = code[i]
        r = min(B - 1, int(y[i] * B))
        pooled[c, r] += 1
        for u in range(len(unary)):
            if feat[i, unary[u]]:
                uon[c, u, r] += 1
        for k in range(len(pairs)):
            g = int(feat[i, pairs[k, 1]]) if phase[i, pairs[k, 0]] else 2
            pn[c, k, g, r] += 1
            ps[c, k, g, r] += y[i]
    choice = np.full(C, -1, np.int64)
    bn = np.zeros((C, 3, B), np.int64)
    bs = np.zeros((C, 3, B))
    edge = np.zeros(C)
    ucost = np.log(max(1, len(unary)))
    pcost = np.log(max(1, len(pairs)))
    for c in range(C):
        N = pooled[c].sum()
        if N < 3:
            continue
        base = gamma[pooled[c]].sum() - norm[N]
        threshold = 0.0
        for u in range(len(unary)):
            on = uon[c, u]
            n = on.sum()
            if n and n < N:
                score = gamma[on].sum() + gamma[pooled[c] - on].sum() - norm[n] - norm[N - n] - base - ucost
                threshold = max(threshold, score)
        best = threshold
        for p in range(len(pairs)):
            score = -base - pcost
            for g in range(3):
                n = pn[c, p, g].sum()
                if not n:
                    score = -np.inf
                    break
                score += gamma[pn[c, p, g]].sum() - norm[n]
            if score > best:
                best = score
                choice[c] = p
        if choice[c] >= 0:
            bn[c] = pn[c, choice[c]]
            bs[c] = ps[c, choice[c]]
            edge[c] = best - threshold
    return choice, bn, bs, edge


def ordinary_rules(memory, rule):
    """Choose one supported moderator by explained energy per credited parent."""
    result = []
    for slot, cue, eligible, _, _ in moderators(memory):
        if not eligible.any():
            continue
        for lag in range(memory.L):
            matches = (rule.feature == lag * memory.J + cue) & rule.credited
            parent = matches.any(1) & (memory.joint_edge <= 0.0)
            if not parent.any():
                continue
            n = memory.ctx_n[:, slot, lag]
            amounts = memory.ctx_s[:, slot, lag]
            count = n.sum(-1)
            mean = np.divide(amounts, n, out=np.zeros_like(amounts), where=n > 0.0)
            gain = n.prod(-1) / np.maximum(1.0, count) * np.square(mean[..., 0] - mean[..., 1])
            excess = gain - 0.25 * np.log1p(count) - 0.25 * np.log1p(eligible.sum() - 1)
            good = parent[:, None] & eligible[None, :] & (n > 0).all(-1) & (excess > 0.0)
            best = np.argmax(np.where(good, excess, -np.inf), axis=1)
            for m in np.unique(best[good.any(1)]):
                support = good[:, m] & (best == m)
                result.append(Split(int(cue), int(m), lag, support, gain[:, m], slot))
    return result


def context_law(memory, splits, features, onsets, means, probs, atoms):
    """Apply observed conditional laws; group zero always means unsplit."""
    mass = probs.copy()
    values = np.broadcast_to(atoms, probs.shape).copy()
    ids = np.zeros_like(means, dtype=int)
    counts = np.zeros_like(means)
    previous_gain = np.zeros_like(means)
    for cue, moderator, lag, support, gain, slot in splits:
        if np.any(support & (memory.joint_edge > 0.0)):
            continue  # Three-way laws below replace all queries, even without onset.
        onset = onsets[:, lag * memory.J + cue]
        branch = features[:, lag * memory.J + moderator].astype(int)
        use = onset[:, None] & support[None, :] & (gain > previous_gain)
        if not use.any():
            continue
        hist = memory.ctx_atoms[:, slot, lag, moderator][:, branch, :].transpose(1, 0, 2)
        sums = memory.ctx_amount[:, slot, lag, moderator][:, branch, :].transpose(1, 0, 2)
        alpha = hist + 1.0 / memory.B
        mass[use] = (alpha / alpha.sum(-1, keepdims=True))[use]
        values[use] = ((sums + memory.center / memory.B) / alpha)[use]
        previous_gain[use] = np.broadcast_to(gain, use.shape)[use]
        ids[use] = np.broadcast_to(1 + 2 * (slot * memory.L + lag) + branch[:, None], use.shape)[use]
        counts[use] = alpha.sum(-1)[use]
    base = 1 + 2 * len(memory.anchors) * memory.L
    for c in np.flatnonzero(memory.joint_edge > 0.0):
        cue, moderator, lag, slot = memory.joint_key[c]
        branch = np.where(
            onsets[:, lag * memory.J + cue], features[:, lag * memory.J + moderator].astype(int), 2
        )
        mass[:, c] = memory.joint_prob[c, branch]
        values[:, c] = memory.joint_amount[c, branch]
        counts[:, c] = memory.joint_count[c, branch].sum(1)
        ids[:, c] = base + 3 * (slot * memory.L + lag) + branch
    return (mass * values).sum(-1), mass, values, counts, ids


def paired_offer(memory, rule, features, onsets, *, shift=False):
    """§6.3. A conditional upper offer is allowed only at its credited parent."""
    out = np.zeros(memory.C)
    for slot, cue, eligible, baseline, rate in moderators(memory, require_absence=True):
        if not eligible.any():
            continue
        m = int(np.argmax(np.where(eligible, memory.assoc[slot], -np.inf)))
        rarity = (1.0 - baseline[cue]) * memory.onset_total[cue] / (0.5 + memory.past_on[cue])
        for lag in np.flatnonzero(onsets.reshape(memory.L, memory.J)[:, cue]):
            if shift and lag == 0:
                continue
            branch = int(features[lag * memory.J + m])
            counts = memory.ctx_n[:, slot, lag, m]
            sums = memory.ctx_s[:, slot, lag, m]
            prior = (sums.sum(1) + 0.5) / (1.0 + counts.sum(1))
            mean = (sums[:, branch] + prior) / (1.0 + counts[:, branch])
            weight = (
                rarity * (rate[m] - baseline[m]) / max(rate[m] if branch == 0 else 1.0 - baseline[m], 1e-12)
            )
            upper = mean + weight * (1.0 - mean) / np.sqrt(1.0 + counts[:, branch])
            credited = ((rule.feature == lag * memory.J + cue) & rule.credited).any(1)
            out = np.maximum(out, upper * credited)
    return out


def information_features(memory, features, onsets):
    """§6.4. Yield the slice of real evidence a repeated observation could inform."""
    for slot, cue, eligible, _, rate in moderators(memory, require_absence=True):
        if not onsets[cue] or memory.anchor_n[slot] < 2:
            continue
        freq = (memory.onset_total[cue] + 0.5) / (1.0 + memory.total)
        paired = bool(eligible.any())
        if paired:
            moderator = int(np.argmax(np.where(eligible, memory.assoc[slot], -np.inf)))
            branch = int(features[moderator])
            freq *= rate[moderator] if branch else 1.0 - rate[moderator]
        else:
            moderator, branch = cue, 1
        counts = memory.ctx_atoms[:, slot, 0, moderator, branch]
        sums = memory.ctx_amount[:, slot, 0, moderator, branch]
        yield counts, sums, freq, paired, int(cue)
