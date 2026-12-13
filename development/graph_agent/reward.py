"""What a *real* transition teaches us (spec §§5–6).

RewardMemory owns the observation window and the fitted statistics. Arrays
are indexed by sensory channel J, action A, lag L, encoded arrival C, or
reward bin B. A code is a bitset over the live control slots, not an action.
Readout methods never update counts; hypothetical updates live in planning.
"""

from collections import deque
from math import lgamma
from typing import NamedTuple

import numpy as np

from . import partitions
from .information import mixed_atoms, model_log_odds


class Transition(NamedTuple):
    origin: np.ndarray
    action: int
    reward: float
    arrival: np.ndarray
    features: np.ndarray
    onsets: np.ndarray


class Rule(NamedTuple):
    """A credited parent is a (lag, sensor) flattened as lag * J + sensor."""

    feature: np.ndarray
    credited: np.ndarray
    on_probability: np.ndarray
    atoms: np.ndarray
    probabilities: np.ndarray


class RewardMemory:
    B = 16
    P = 1  # At most one credited parent per arrival.
    # These are precisely the statistics archived/recalled together on a mode switch.
    MODE_TABLES = (
        "trans",
        "trans_total",
        "control_mass",
        "type_count",
        "type_sum",
        "on",
        "evidence_type",
        "onset",
        "onset_reward",
    )

    def __init__(self, J, A, lag):
        self.J, self.A, self.L = J, A, lag + 1
        self.k = min(J, 4)
        self.C = C = 2**self.k
        self.F = 1 + self.L * J  # Includes the intercept used by the feature encoder.
        features = self.F - 1
        self._zero = np.zeros(J)
        self._j = np.arange(J)
        self.ci = np.arange(C)
        self.center = (np.arange(self.B) + 0.5) / self.B
        self.replay = deque(maxlen=2 * C * A)

        # Lifetime estimates survive slot changes and transitions between modes.
        self.total = 0
        self.present = np.zeros(features)
        self.onset_total = np.zeros(J)
        self.past_on = np.zeros(J)
        self.slots = np.full(self.k, -1, int)
        self.binary = 2 ** np.arange(self.k)
        self.base = np.zeros((J, 2, 2))
        self.split = np.zeros((J, A, 2, 2))
        self.evidence = np.zeros(J)
        self.known_mode_roles = np.zeros(J, bool)

        # One active reward/motion model; one archived mode; short witness rows.
        self.trans = np.zeros((A, C, C))
        self.trans_total = np.zeros((A, C))
        self.control_mass = np.zeros(C)
        self.type_count = np.zeros((C, self.B))
        self.type_sum = np.zeros_like(self.type_count)
        self.on = np.zeros((C, self.B, features))
        self.evidence_type = np.zeros((C, features))
        self.onset = np.zeros_like(self.evidence_type)
        self.onset_reward = np.zeros_like(self.onset)
        self.recent_trans = np.zeros_like(self.trans)
        self.archive_mode = None
        self._log_change = np.zeros(2)
        self._mode_steps = self.switches = 0
        self.info_age = np.arange(1, 2 * self.replay.maxlen + 1, dtype=float)

        # Cue discovery is lifetime-based. Its conditional moments are scoped.
        self.anchors = np.full(self.k, -1, int)
        self.assoc = np.zeros((self.k, J))
        self.pair_on = np.zeros_like(self.assoc)
        self.anchor_n = np.zeros(self.k)
        self.context_x = np.zeros(J)
        self.context_t = 0
        self.ctx_n = np.zeros((C, self.k, self.L, J, 2))
        self.ctx_s = np.zeros_like(self.ctx_n)
        self.ctx_atoms = np.zeros((*self.ctx_n.shape, self.B))
        self.ctx_amount = np.zeros_like(self.ctx_atoms)

        # Compound winners are recomputed from one bounded support, not archived.
        self.joint_key = np.full((C, 4), -1, int)
        self.joint_count = np.zeros((C, 3, self.B))
        self.joint_prob = np.zeros_like(self.joint_count)
        self.joint_amount = np.zeros_like(self.joint_count)
        self.joint_edge = np.zeros(C)
        prior = 1.0 / self.B
        lengths = range(self.replay.maxlen + 1)
        self._joint_gamma = np.array([lgamma(n + prior) - lgamma(prior) for n in lengths])
        self._joint_norm = np.array([lgamma(n + 1.0) for n in lengths])

    def input(self, b, hist):
        """Current and lagged bits, including the intercept at position zero."""
        lags = [hist[-d] if d <= len(hist) else self._zero for d in range(1, self.L)]
        return np.concatenate(([True], b > 0.5, *(row > 0.5 for row in lags))).astype(int)

    def phase(self, b, hist):
        """Rising edges, in the same lag order as input without the intercept."""
        past = [hist[-d] if d <= len(hist) else self._zero for d in range(1, self.L + 1)]
        lags = np.stack([b, *past]) > 0.5
        return (lags[:-1] & ~lags[1:]).ravel()

    def code(self, bits):
        return ((bits[..., np.maximum(self.slots, 0)] > 0.5) * (self.slots >= 0)) @ self.binary

    def learn_joint(self, b, hist, action, reward, arrival):
        """One ordered update. A recode rebuilds local tables but never re-learns lifetime evidence."""
        if not np.isfinite(reward) or not 0.0 <= reward <= 1.0:
            raise ValueError("bounded real reward must be in [0,1]")
        row = Transition(
            b.copy(), action, reward, arrival.copy(), self.input(b, hist)[1:], self.phase(b, hist)
        )
        self.total += 1
        self.present += row.features
        self.onset_total += row.onsets[: self.J]
        self.past_on += b
        self.replay.append(row)

        switches_before = self.switches
        recoded = self._observe_controls(b, action, arrival)
        if recoded:
            self._reset_scope()
            for old in self.replay:
                self._record(*old, allow_switch=False)
        else:
            self._record(*row)

        new_anchors = self._observe_anchors(b)
        if recoded or new_anchors or self.switches != switches_before:
            for table in (self.ctx_n, self.ctx_s, self.ctx_atoms, self.ctx_amount):
                table.fill(0.0)
            for old in self.replay:
                self._record_context(*old)
        else:
            self._record_context(*row)
        self.refresh_joint()

    def _observe_controls(self, b, action, arrival):
        """§5.1. Action association is not enough: a controlled bit must also support dwell."""
        x, y = (b > 0.5).astype(int), (arrival > 0.5).astype(int)
        j = self._j
        pooled, specific = self.base[j, x], self.split[j, action, x]
        self.evidence += np.log((specific[j, y] + 0.5) / (specific.sum(1) + 1.0)) - np.log(
            (pooled[j, y] + 0.5) / (pooled.sum(1) + 1.0)
        )
        self.base[j, x, y] += 1.0
        self.split[j, action, x, y] += 1.0
        p = (self.split[..., 1] + 0.5) / (1.0 + self.split.sum(-1))
        separation = p.max(1) - p.min(1)
        eligible = (separation.max(1) > 0.5) & (separation[:, 1] > 0.5) & (self.evidence > np.log1p(self.J))
        eligible |= self.known_mode_roles
        before = self.slots.copy()
        self.slots[~eligible[np.maximum(0, self.slots)]] = -1
        score = np.where(eligible, self.evidence, -np.inf)
        score[self.slots[self.slots >= 0]] = -np.inf
        for slot in np.flatnonzero(self.slots < 0):
            sensor = int(np.argmax(score))
            if not np.isfinite(score[sensor]):
                break
            self.slots[slot] = sensor
            score[sensor] = -np.inf
        return not np.array_equal(before, self.slots)

    def _reset_scope(self):
        """Codes have changed meaning. Neither archive nor recent rows can be reused."""
        self.archive_mode = None
        self._mode_steps = 0
        self.recent_trans.fill(0.0)
        self._log_change.fill(0.0)
        for name in self.MODE_TABLES:
            getattr(self, name).fill(0.0)

    def _switch(self, recalled):
        """Keep the short witness rows; swap or reset exactly one coherent mode."""
        previous = {name: getattr(self, name).copy() for name in self.MODE_TABLES}
        for name in self.MODE_TABLES:
            getattr(self, name)[...] = self.archive_mode[name] if recalled else 0.0
        self.archive_mode = previous
        self.known_mode_roles[self.slots[self.slots >= 0]] = True
        self.replay.clear()
        self._log_change.fill(0.0)
        self._mode_steps = 0
        self.switches += 1

    def _arrival_prior(self):
        valid = (self.ci & int(self.binary[self.slots < 0].sum())) == 0
        base = (self.control_mass + 0.5) * valid
        return base / base.sum(), valid

    def all_transitions(self):
        """T[action, origin, arrival]. Only valid codes receive prior mass."""
        prior, _ = self._arrival_prior()
        counts = self.trans + prior
        return counts / counts.sum(-1, keepdims=True)

    def _check_mode(self, action, origin, arrival):
        """§5.2. Compare the recent and archived predictors *before* recording this row."""
        base, valid = self._arrival_prior()

        def probability(table):
            row = table[action, origin]
            return ((row + base) / (1.0 + row.sum()))[arrival]

        current = probability(self.trans)
        recent = probability(self.recent_trans)
        archived = current if self.archive_mode is None else probability(self.archive_mode["trans"])
        self._log_change = np.maximum(0.0, self._log_change + np.log(np.array([recent, archived]) / current))
        winner = int(np.argmax(self._log_change))
        if self._log_change[winner] <= np.log1p(self._mode_steps) + np.log1p(valid.sum()):
            return False
        self._switch(winner == 1 and self.archive_mode is not None)
        return True

    def _record(self, b, action, reward, arrival, features, onsets, *, allow_switch=True):
        origin, c = int(self.code(b)), int(self.code(arrival))
        if allow_switch and self.trans_total[action, origin] > 0 and (self.slots >= 0).any():
            if self._check_mode(action, origin, c):
                # The triggering row starts the new window.
                self.replay.append(
                    Transition(b.copy(), action, reward, arrival.copy(), features.copy(), onsets.copy())
                )
        self.recent_trans[action, origin] *= 0.5
        self.recent_trans[action, origin, c] += 1.0
        self._mode_steps += 1
        self.trans[action, origin, c] += 1.0
        self.trans_total[action, origin] += 1.0

        k = min(self.B - 1, int(reward * self.B))
        counts = self.type_count[c]
        pooled = (self.on[c].sum(0) + 0.5) / (1.0 + counts.sum())
        split = (self.on[c, k] + 0.5) / (1.0 + counts[k])
        self.evidence_type[c] += np.log(
            np.where(features, split, 1.0 - split) / np.where(features, pooled, 1.0 - pooled)
        )
        self.type_count[c, k] += 1.0
        self.type_sum[c, k] += reward
        self.on[c, k] += features
        self.control_mass[c] += 1.0
        self.onset[c] += onsets
        self.onset_reward[c] += reward * onsets

    def _observe_anchors(self, b):
        """§5.3. Replace discarded cue slots; keep evidence for retained anchors."""
        intensity = self.onset_total / (0.5 + self.past_on)
        strength = intensity * (1.0 - (self.past_on + 0.5) / (1.0 + self.total)) * np.sqrt(self.onset_total)
        strength[self.slots[self.slots >= 0]] = 0.0
        desired = np.argpartition(-strength, self.k - 1)[: self.k]
        desired = desired[strength[desired] > 0.0]
        abandoned = np.flatnonzero(~np.isin(self.anchors, desired))
        replacement = iter([j for j in desired if j not in self.anchors])
        revised = False
        for slot in abandoned:
            j = next(replacement, -1)
            if self.anchors[slot] == j:
                continue
            self.anchors[slot] = j
            self.assoc[slot] = self.pair_on[slot] = 0.0
            self.anchor_n[slot] = 0.0
            revised = True
        base = (self.context_x + 0.5) / (1.0 + self.context_t)
        for d, j in enumerate(self.anchors):
            if j < 0 or not b[j]:
                continue
            alt = (self.pair_on[d] + 0.5) / (1.0 + self.anchor_n[d])
            self.assoc[d] += np.log(np.where(b, alt, 1.0 - alt) / np.where(b, base, 1.0 - base))
            self.pair_on[d] += b
            self.anchor_n[d] += 1.0
        self.context_x += b
        self.context_t += 1
        return revised

    def _record_context(self, origin, action, reward, arrival, features, onsets):
        """Update amounts, counts and their binned versions in the same pass."""
        c = int(self.code(arrival))
        k = min(self.B - 1, int(reward * self.B))
        bits, rising = features.reshape(self.L, self.J), onsets.reshape(self.L, self.J)
        for d, j in enumerate(self.anchors):
            if j < 0:
                continue
            for lag in np.flatnonzero(rising[:, j]):
                key = (c, d, lag, self._j, bits[lag].astype(int))
                self.ctx_n[key] += 1.0
                self.ctx_s[key] += reward
                self.ctx_atoms[(*key, k)] += 1.0
                self.ctx_amount[(*key, k)] += reward

    def refresh_joint(self):
        """Fit one partition per arrival on the same bounded real window (§5.4)."""
        self.joint_key.fill(-1)
        self.joint_edge.fill(0.0)
        if not (self.slots >= 0).any() or not self.replay:
            return
        unary, pairs, keys = partitions.joint_basis(self)
        if not pairs:
            return
        _, _, rewards, arrivals, features, onsets = zip(*self.replay)
        winners, counts, sums, margin = partitions.select(
            np.asarray(features, bool),
            np.asarray(onsets, bool),
            np.asarray(rewards),
            self.code(np.asarray(arrivals)),
            unary,
            np.asarray(pairs),
            self.C,
            self.B,
            self._joint_gamma,
            self._joint_norm,
        )
        active = winners >= 0
        if not active.any():
            return
        self.joint_key[active] = np.asarray(keys)[winners[active]]
        alpha = counts[active] + 1.0 / self.B
        self.joint_count[active] = alpha
        self.joint_prob[active] = alpha / alpha.sum(-1, keepdims=True)
        self.joint_amount[active] = (sums[active] + self.center / self.B) / alpha
        self.joint_edge = margin

    # Read-only queries. The planner uses the same law at the root and on every branch.

    def rule(self):
        """§6.1. Pick a unary parent unless the joint selector supplied a stronger law."""
        eligible = ~np.tile(np.isin(self._j, self.slots), self.L)
        score = np.where(eligible, self.evidence_type, -np.inf)
        indices = np.argpartition(-score, self.P - 1, axis=1)[:, : self.P]
        credited = np.take_along_axis(score, indices, axis=1) > np.log1p(self.F - 1)
        joint = np.flatnonzero(self.joint_edge > 0.0)
        sensor, _, lag, _ = self.joint_key[joint].T
        indices[joint, 0] = lag * self.J + sensor
        credited[joint, 0] = True
        counts = self.type_count
        on = np.take_along_axis(self.on, indices[:, None, :], axis=2)
        conditional = (on + 0.5) / (1.0 + counts[:, :, None])
        atoms = (self.type_sum + self.center[None, :] / self.B) / (counts + 1.0 / self.B)
        prob = (counts + 1.0 / self.B) / (1.0 + counts.sum(1)[:, None])
        return Rule(indices, credited, conditional, atoms, prob)

    def likelihood(self, rule, features):
        """Return the mean and law as well as likelihood terms for a one-atom update."""
        matches = np.where(
            features[..., rule.feature][:, :, None, :], rule.on_probability, 1.0 - rule.on_probability
        )
        likelihood = np.prod(np.where(rule.credited[:, None, :], matches, 1.0), axis=-1)
        mass = (1.0 + self.control_mass[:, None]) * rule.probabilities
        weighted = mass * likelihood
        normalizer = weighted.sum(-1)
        probability = weighted / normalizer[..., None]
        return (probability * rule.atoms).sum(-1), probability, likelihood, normalizer

    def signed_rules(self, rule):
        """Ordinary conditional rules never override an admitted compound."""
        rules = partitions.ordinary_rules(self, rule)
        for c in np.flatnonzero(self.joint_edge > 0.0):
            j, m, lag, slot = self.joint_key[c]
            rules.append(partitions.Split(int(j), int(m), int(lag), self.ci == c, self.joint_edge, int(slot)))
        return rules

    def context_moment(self, splits, features, onsets, means, probs, atoms):
        """§6.2. Return an explicit group id to guard the hypothetical update."""
        return partitions.context_law(self, splits, features, onsets, means, probs, atoms)

    def provisional(self, rule):
        """§6.3. Upper offer for a witnessed cue with no credited parent."""
        allowed = ~np.tile(np.isin(self._j, self.slots), self.L)
        n = self.onset
        mean = (self.onset_reward + 0.5) / (1.0 + n)
        intensity = np.tile(self.onset_total / (0.5 + self.past_on), self.L)
        prevalence = (0.5 + self.present) / (1.0 + self.total)
        upper = mean + (1.0 - mean) * intensity * (1.0 - prevalence) / np.sqrt(1.0 + n)
        upper *= allowed
        upper *= ~rule.credited.any(1)[:, None]
        return np.maximum(0.0, upper)

    def refine_root(self, probability, atoms, rule, features, onsets):
        """§6.4. Only paired features on uncredited arrivals can change the root."""
        base_probability, base_atoms = probability, atoms
        probability, atoms = probability.copy(), atoms.copy()
        best = np.full(self.C, -np.inf)
        prior, log_odds = 1.0 / self.B, -np.log(len(self.anchors))
        for counts, sums, _, paired, _ in partitions.information_features(self, features, onsets):
            if not paired:
                continue
            for c in np.flatnonzero((counts.sum(1) > 0.0) & ~rule.credited.any(1)):
                odds = model_log_odds(self.type_count[c], counts[c], prior, log_odds)
                if odds <= best[c]:
                    continue
                best[c] = odds
                probability[c], atoms[c] = mixed_atoms(
                    base_probability[c], base_atoms[c], counts[c], sums[c], self.center, odds
                )
        return (probability * atoms).sum(1), probability, atoms, np.isfinite(best)

    def action_partition(self, bits, features, onsets):
        """§7. Compare action-specific and pooled bins only on a matched, unchanged context.

        Return None if the comparison is ineligible. A rejected split still carries
        the counts and log evidence so the decision record can explain the fallback.
        """
        if self.A < 2 or len(self.replay) < 2 * self.A or (self.slots >= 0).any() or onsets.any():
            return None
        if any(
            not np.array_equal(bits, arrival) or not np.array_equal(features, x) or onset.any()
            for _, _, _, arrival, x, onset in reversed(self.replay)
        ):
            return None
        _, actions, rewards, *_ = zip(*self.replay)
        rewards = np.asarray(rewards)
        bins = np.minimum(self.B - 1, (self.B * rewards).astype(int))
        key = np.asarray(actions) * self.B + bins
        counts = np.bincount(key, minlength=self.A * self.B).reshape(self.A, self.B)
        visits = counts.sum(1)
        if (visits < 2).any():
            return None
        pooled = self._joint_gamma[counts.sum(0)].sum() - self._joint_norm[len(rewards)]
        split = (self._joint_gamma[counts].sum(1) - self._joint_norm[visits]).sum()
        if split <= pooled:
            return ActionPartition(visits, split - pooled, None, None)
        sums = np.bincount(key, weights=rewards, minlength=counts.size).reshape(counts.shape)
        alpha = counts + 1.0 / self.B
        mass = visits + 1.0
        probs = alpha / mass[:, None]
        atoms = (sums + self.center / self.B) / alpha
        mean = (probs * atoms).sum(1)
        # One simulated atom updates only the action taken. All others retain their mean.
        other = np.where(np.eye(self.A, dtype=bool), -np.inf, mean).max(1)
        updated = mean[:, None] + (atoms - mean[:, None]) / (1.0 + mass[:, None])
        future = (probs * np.clip(np.maximum(other[:, None], updated), 0.0, 1.0)).sum(1)
        return ActionPartition(visits, split - pooled, mean, future)


class ActionPartition(NamedTuple):
    visits: np.ndarray
    log_evidence: float
    mean: np.ndarray | None
    future: np.ndarray | None
