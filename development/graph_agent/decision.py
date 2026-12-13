"""Immutable record of one real decision, not a reconstruction after learning."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class Arrival:
    """A possible destination, encoded as a bitset over the live control slots."""

    code: int
    observations: int
    law: str
    mean: float
    offer: float


@dataclass(frozen=True, slots=True)
class Alternative:
    """One action. Its two-step score is NOT a reward probability.

    The first two terms are expectations for display. The calculator
    contracts their sum once (before_pull), preserving the order of §9.
    Each per-arrival tuple is in the order of Plan.arrivals.
    """

    action: int
    score: float
    route: str
    immediate: float
    continuation: float
    before_pull: float
    pull: float
    optimistic: float
    fixed: float | None
    option: float | None
    trials_from_origin: int | None = None
    arrival_probabilities: tuple[float, ...] = ()
    continuation_by_arrival: tuple[float, ...] = ()
    fixed_by_arrival: tuple[float, ...] = ()

    @property
    def without_pull(self) -> float:
        """Remove only the first-action pull; the competing route stays intact."""
        if self.fixed is None:
            return self.before_pull
        return max(self.before_pull, self.fixed + self.option)


@dataclass(frozen=True, slots=True)
class Plan:
    """Only scalars and tuples survive the query. No references to mutable arrays."""

    alternatives: tuple[Alternative, ...]
    projection: str
    controlled_sensors: tuple[int | None, ...] = ()
    origin: int | None = None
    arrivals: tuple[Arrival, ...] = ()
    action_visits: tuple[int, ...] = ()
    split_log_evidence: float | None = None

    @property
    def scores(self):
        return np.array([a.score for a in self.alternatives])

    @property
    def ties(self):
        scores = self.scores
        return tuple(map(int, np.flatnonzero(scores == scores.max())))


@dataclass(frozen=True, slots=True)
class Decision:
    """The actual choice, including the complete set of exact maxima."""

    action: int
    plan: Plan

    @property
    def scores(self):
        return tuple(a.score for a in self.plan.alternatives)

    @property
    def ties(self):
        return self.plan.ties

    def _reason(self):
        if self.action not in self.ties:
            return f"external override; model maxima {self.ties}"
        if len(self.ties) > 1:
            return f"seeded choice among exact ties {self.ties}"
        if len(self.scores) == 1:
            return "only available action"
        rows = self.plan.alternatives
        winner = rows[self.action]
        second = max((a for a in rows if a.action != self.action), key=lambda a: a.score)
        result = f"beat action {second.action} by {winner.score - second.score:.6g}"
        if winner.without_pull < max(a.without_pull for a in rows):
            best = max(a.without_pull for a in rows)
            leaders = [str(a.action) for a in rows if a.without_pull == best]
            result += f". Without the first-action pull, the lead goes to {', '.join(leaders)}"
        elif winner.route == "fixed + information":
            # Hold both forecasts fixed, removing only the information option.
            def without_option(a):
                return max(a.optimistic, a.fixed)

            rival = max(rows, key=without_option)
            if without_option(rival) > without_option(winner):
                result += f". Without the information option, action {rival.action} scores higher"
        return result

    def explain(self) -> str:
        """Give the closest alternative, mechanism, evidence and both competing scores."""
        plan = self.plan
        lines = [f"Action {self.action}: {self._reason()}. Projection: {plan.projection}."]
        if plan.split_log_evidence is not None:
            decision = "accepted" if plan.split_log_evidence > 0 else "rejected"
            lines.append(
                f"Action split {decision}: visits={plan.action_visits}, "
                f"log evidence={plan.split_log_evidence:.6g}."
            )
        slots = [f"bit {i}=sensor {s}" for i, s in enumerate(plan.controlled_sensors) if s is not None]
        if slots:
            lines.append(f"Origin {plan.origin}; " + ", ".join(slots) + ".")
        for a in plan.arrivals:
            if a.law != "pooled" or (a.observations and a.mean != a.offer):
                lines.append(
                    f"  Arrival {a.code}: {a.law}; n={a.observations}, mean={a.mean:.6g}, offer={a.offer:.6g}."
                )
        for a in plan.alternatives:
            terms = f"now {a.immediate:.6g} + next {a.continuation:.6g}"
            if plan.projection != "action split":
                terms += f" + pull {a.pull:.6g} (n={a.trials_from_origin}) = {a.optimistic:.6g}"
            if a.fixed is not None:
                terms += f" vs fixed {a.fixed:.6g} + information {a.option:.6g} = {a.fixed + a.option:.6g}"
            lines.append(f"  {a.action}: {terms} -> {a.score:.6g} ({a.route})")
        return "\n".join(lines)
