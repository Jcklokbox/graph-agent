"""Score actions without mutating state (§7 of the specification).

The policy chooses a first action, observes an arrival and a reward atom,
then chooses a second action. In particular E[max Q] is not max E[Q].
All work arrays are scratch space for one call. Only a small Plan escapes.
"""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from .decision import Alternative, Arrival, Plan
from .information import repeated_option
from .partitions import Split, paired_offer
from .reward import ActionPartition, RewardMemory, Rule
from .sensory.projection import conditional_draws, factor_current, finite_marginal


def plan(model, observation, uniforms) -> Plan:
    """Two possible mechanisms: direct action payoffs or controlled arrivals."""
    memory = model.reward
    bits = model._bits(observation)
    features = memory.input(bits, model.hist)[1:]
    onsets = memory.phase(bits, model.hist)
    split = memory.action_partition(bits, features, onsets)
    if split is not None and split.mean is not None:
        return _action_plan(split)

    root = _root(memory, bits, model.hist, features, onsets)
    branches = _continuations(model, observation, uniforms, root)
    return _compare(memory, root, branches, split, model.ch)


def _action_plan(split: ActionPartition) -> Plan:
    scores = split.mean + split.future
    rows = tuple(
        Alternative(
            action=i,
            score=float(score),
            route="action split",
            immediate=float(split.mean[i]),
            continuation=float(split.future[i]),
            before_pull=float(score),
            pull=0.0,
            optimistic=float(score),
            fixed=None,
            option=None,
        )
        for i, score in enumerate(scores)
    )
    return Plan(
        alternatives=rows,
        projection="action split",
        action_visits=tuple(map(int, split.visits)),
        split_log_evidence=float(split.log_evidence),
    )


@dataclass(slots=True)
class Root:
    """Facts shared by every first action. Arrays indexed by arrival are not observations."""

    origin: int
    states: np.ndarray
    trans: np.ndarray
    witnessed: np.ndarray
    control: np.ndarray
    marks: np.ndarray
    relevant: np.ndarray
    features: np.ndarray
    onsets: np.ndarray
    lagged_features: np.ndarray
    lagged_onsets: np.ndarray
    rule: Rule
    splits: list[Split]
    mean: np.ndarray
    probability: np.ndarray
    atoms: np.ndarray
    group: np.ndarray
    refined: np.ndarray
    upper: np.ndarray
    immediate: np.ndarray
    pair_next: np.ndarray

    @property
    def projection(self):
        if not len(self.relevant):
            return "no residual cues"
        return "exact" if len(self.relevant) <= 3 else "sampled"


def _root(memory, bits, history, features, onsets):
    """Fit the current reward law once. Optimism changes offers, never atom probabilities."""
    rule = memory.rule()
    mean, prob, _, _ = memory.likelihood(rule, features[None, :])
    splits = memory.signed_rules(rule)
    atoms, group = rule.atoms, np.zeros(memory.C, dtype=int)
    if splits:
        mean, prob, values, _, groups = memory.context_moment(
            splits, features[None, :], onsets[None, :], mean, prob, atoms
        )
        atoms, group = values[0], groups[0]
    mean, prob = mean[0], prob[0]
    active = memory.slots >= 0
    control = memory.slots[active]
    refined = np.zeros(memory.C, bool)
    if len(control):
        mean, prob, atoms, refined = memory.refine_root(prob, atoms, rule, features, onsets)

    upper = memory.provisional(rule)
    pair_now = paired_offer(memory, rule, features, onsets)
    immediate = np.maximum(mean, (upper * onsets).max(1))
    immediate = np.maximum(immediate, np.where(group == 0, pair_now, 0.0))
    immediate = np.where(refined, mean, immediate)

    # After the first action, everything except lag zero is already known.
    shifted = (*history, bits)
    lagged = memory.input(bits, shifted)[1 + memory.J :]
    lagged_onsets = memory.phase(bits, shifted)[memory.J :]
    pair_next = paired_offer(
        memory,
        rule,
        np.r_[np.zeros(memory.J), lagged],
        np.r_[np.zeros(memory.J, bool), lagged_onsets],
        shift=True,
    )
    trans = memory.all_transitions()
    origin = int(memory.code(bits))
    states = np.flatnonzero(np.any(trans[:, origin, :] > 0.0, axis=0))
    marks = (states[:, None] & memory.binary[active]) != 0
    credited = rule.feature[rule.credited]
    moderators = np.array([s.moderator for s in splits if s.lag == 0], dtype=int)
    relevant = np.unique(np.r_[credited[credited < memory.J], moderators])
    return Root(
        origin=origin,
        states=states,
        trans=trans,
        witnessed=memory.control_mass > 0.0,
        control=control,
        marks=marks,
        relevant=relevant,
        features=features,
        onsets=onsets,
        lagged_features=lagged,
        lagged_onsets=lagged_onsets,
        rule=rule,
        splits=splits,
        mean=mean,
        probability=prob,
        atoms=atoms,
        group=group,
        refined=refined,
        upper=upper,
        immediate=immediate,
        pair_next=pair_next,
    )


class Continuation(NamedTuple):
    optimistic: np.ndarray
    fixed: np.ndarray


def _continuation_table(memory: RewardMemory, root: Root, residual, *, standalone_fixed=False):
    """Evaluate every residual pattern × reachable arrival × first reward atom.

    First combine the residual bits with the controlled bits. For each
    hypothetical arrival, recompute the next reward law and apply the one
    possible atom update at that *same* arrival and group. Both forecasts
    use the same draws and correction.
    """
    states = root.states
    bits = np.repeat(residual, len(states), axis=0)
    bits[:, root.control] = np.tile(root.marks, (len(residual), 1))
    features = np.column_stack(
        (bits, np.broadcast_to(root.lagged_features, (len(bits), len(root.lagged_features))))
    ).astype(bool)
    onset = (bits > 0.5) & ~(root.features[: memory.J] > 0.5)
    onsets = np.column_stack(
        (onset, np.broadcast_to(root.lagged_onsets, (len(bits), len(root.lagged_onsets))))
    )
    mean, prob, likelihood, normalizer = memory.likelihood(root.rule, features)
    group = np.zeros_like(mean, dtype=int)
    if root.splits:
        mean, _, _, counts, group = memory.context_moment(
            root.splits, features, onsets, mean, prob, root.rule.atoms
        )

    onsets[:, : memory.J] = False  # No novelty credit for triggers not yet observed.
    upper = np.maximum(mean.copy(), np.max(onsets[:, None, :] * root.upper, axis=-1))
    upper = np.maximum(upper, np.where(group == 0, root.pair_next, 0.0))

    c = np.tile(states, len(residual))
    rows = np.arange(len(c))
    motion = root.trans[:, c, :].transpose(1, 0, 2)
    diff = root.atoms[c] - mean[rows, c, None]
    weights = likelihood[rows, c, :]
    delta = weights / (normalizer[rows, c, None] + weights) * diff
    if root.splits:
        current = group[rows, c]
        delta = np.where((current > 0)[:, None], diff / (1.0 + counts[rows, c, None]), delta)
        delta *= (current == root.group[c])[:, None]
    correction = motion[rows, :, c, None] * delta[:, None, :]

    def after_observing(next_values):
        # Choose the second action after the first reward has been observed.
        best = np.clip((next_values[:, :, None] + correction).max(1), 0.0, 1.0)
        return (best * root.probability[c]).sum(1).reshape(len(residual), len(states))

    optimistic = np.einsum("baj,bj->ba", motion, upper)
    peak = np.max(np.where(root.witnessed, upper, -np.inf), axis=1) if root.witnessed.any() else upper.max(1)
    optimistic += (peak[:, None] - optimistic) / (2.0 + memory.trans_total[:, c].T)
    # The diagnostic historically reduced a contiguous copy, whereas the
    # live shared forecast reduces the original (sometimes strided) view.
    # NumPy's reduction order differs in the last bit. Preserve both contracts.
    fixed_input = mean.copy(order="C") if standalone_fixed else mean
    fixed = np.einsum("baj,bj->ba", motion, fixed_input)
    return Continuation(after_observing(optimistic), after_observing(fixed))


def _continuations(model, observation, uniforms, root, *, standalone_fixed=False):
    """Exact supports share their table. Their probabilities still depend on the action."""

    def evaluate(residual):
        return _continuation_table(model.reward, root, residual, standalone_fixed=standalone_fixed)

    if len(root.relevant) == 0:
        common = evaluate(np.zeros((1, model.J)))
        return [Continuation(np.ones(1) @ common.optimistic, np.ones(1) @ common.fixed)] * model.A

    quiet = not model._bits(observation)[~model.slow].any()
    table = None
    result = []
    for weights, mixture, slow_probability, _ in factor_current(model, observation):
        if root.projection == "exact":
            patterns, mass = finite_marginal(
                weights, mixture, model.slow, slow_probability, quiet, root.relevant
            )
            if table is None:
                residual = np.zeros((len(patterns), model.J))
                residual[:, root.relevant] = patterns
                table = evaluate(residual)
        else:
            residual = conditional_draws(
                weights, mixture, model.slow, slow_probability, quiet, uniforms[:, : model.J + 3]
            )
            mass = np.full(len(residual), 1.0 / len(residual))
            table = evaluate(residual)
        result.append(Continuation(mass @ table.optimistic, mass @ table.fixed))
    return result


def _law_name(memory, root, code, channels):
    """Report input coordinates, not internal ranks after removing the value channel."""
    if memory.joint_edge[code] > 0.0:
        cue, moderator, lag, _ = memory.joint_key[code]
        branch = (
            f"moderator {channels[moderator]}={root.features[lag * memory.J + moderator]}"
            if root.onsets[lag * memory.J + cue]
            else f"no onset; moderator {channels[moderator]} ignored"
        )
        return f"joint(cue={channels[cue]}, lag={lag}, {branch})"
    if root.group[code]:
        # A nonzero ordinary group encodes the winning anchor, lag and moderator bit (§6.2).
        index, branch = divmod(int(root.group[code]) - 1, 2)
        slot, lag = divmod(index, memory.L)
        split = next(s for s in root.splits if s.slot == slot and s.lag == lag and s.support[code])
        return f"conditional(cue={channels[split.cue]}, lag={lag}, moderator {channels[split.moderator]}={branch})"
    if root.refined[code]:
        return "soft split"
    if root.rule.credited[code].any():
        lag, cue = divmod(int(root.rule.feature[code, 0]), memory.J)
        return f"unary(cue={channels[cue]}, lag={lag})"
    return "pooled"


def _fixed_values(root, branches):
    return np.array(
        [
            root.trans[a, root.origin, root.states] @ (root.mean[root.states] + branch.fixed)
            for a, branch in enumerate(branches)
        ]
    )


def _compare(memory, root, branches, split, channels):
    """The repeated option competes with the optimistic score, never with the next action."""
    states = root.states
    controlled = len(root.control) > 0
    if controlled:
        fixed = _fixed_values(root, branches)
        option = repeated_option(
            memory, fixed, root.trans[:, root.origin, :], root.rule, root.features, root.onsets
        )
    witnessed = root.witnessed[states]
    rows = []
    for action, continuation in enumerate(branches):
        reach = root.trans[action, root.origin, states]
        now = root.immediate[states]
        future = continuation.optimistic
        joint = now + future
        before_pull = reach @ joint
        peak = joint[witnessed].max() if witnessed.any() else joint.max()
        pull = (peak - before_pull) / (2.0 + memory.trans_total[action, root.origin])
        optimistic = before_pull + pull
        route = "optimistic"
        score = optimistic
        if controlled:
            informed = fixed[action] + option[action]
            score = np.maximum(optimistic, informed)
            if informed == optimistic:
                route = "equal routes"
            elif informed > optimistic:
                route = "fixed + information" if option[action] else "fixed"
        rows.append(
            Alternative(
                action=action,
                score=float(score),
                route=route,
                immediate=float(reach @ now),
                continuation=float(reach @ future),
                before_pull=float(before_pull),
                pull=float(pull),
                optimistic=float(optimistic),
                fixed=float(fixed[action]) if controlled else None,
                option=float(option[action]) if controlled else None,
                trials_from_origin=int(memory.trans_total[action, root.origin]),
                arrival_probabilities=tuple(map(float, reach)),
                continuation_by_arrival=tuple(map(float, future)),
                fixed_by_arrival=tuple(map(float, continuation.fixed)) if controlled else (),
            )
        )
    return Plan(
        alternatives=tuple(rows),
        projection=root.projection,
        controlled_sensors=tuple(channels[i] if i >= 0 else None for i in memory.slots),
        origin=root.origin,
        arrivals=tuple(
            Arrival(
                code=int(c),
                observations=int(memory.control_mass[c]),
                law=_law_name(memory, root, c, channels),
                mean=float(root.mean[c]),
                offer=float(root.immediate[c]),
            )
            for c in states
        ),
        action_visits=() if split is None else tuple(map(int, split.visits)),
        split_log_evidence=None if split is None else float(split.log_evidence),
    )


def provisional_values(model, x, uniforms, optimistic=True):
    """Numerical policy or fixed-law query for existing experimental controls."""
    if optimistic:
        return plan(model, x, uniforms).scores
    memory = model.reward
    bits = model._bits(x)
    features = memory.input(bits, model.hist)[1:]
    onsets = memory.phase(bits, model.hist)
    split = memory.action_partition(bits, features, onsets)
    if split is not None and split.mean is not None:
        return split.mean + split.future
    root = _root(memory, bits, model.hist, features, onsets)
    return _fixed_values(root, _continuations(model, x, uniforms, root, standalone_fixed=True))
