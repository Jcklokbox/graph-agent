"""An immutable record of *one* decision, not a reconstruction after learning."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class Alternative:
    """One row of the plan. The decision score is NOT a reward probability.

    The first two terms are expectations for display. The calculator
    contracts their sum once (before_pull), preserving the order of §9.
    The two routes compete; the option must not be added to optimism.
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
    arrival_probabilities: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class Plan:
    """Only scalars and tuples survive the query; no reference to a model or mutable arrays."""

    alternatives: tuple[Alternative, ...]
    projection: str
    controlled_sensors: tuple[int, ...]
    origin: int | None
    arrivals: tuple[int, ...]
    arrival_laws: tuple[str, ...]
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

    def explain(self) -> str:
        """Show the quantities actually compared, including ties and the losing route."""
        plan = self.plan
        if self.action not in self.ties:
            reason = f"external override; model maxima {self.ties}"
        elif len(self.ties) > 1:
            reason = f"seeded choice among exact ties {self.ties}"
        elif len(self.scores) == 1:
            reason = "only available action"
        else:
            runner_up = max(q for i, q in enumerate(self.scores) if i != self.action)
            reason = f"best score by {self.scores[self.action] - runner_up:.6g}"
        lines = [f"Action {self.action}: {reason}. Projection: {plan.projection}."]
        if plan.split_log_evidence is not None:
            decision = "accepted" if plan.split_log_evidence > 0 else "rejected"
            lines.append(
                f"Action split {decision}: visits={plan.action_visits}, "
                f"log evidence={plan.split_log_evidence:.6g}."
            )
        if plan.arrivals:
            laws = ", ".join(f"{c}: {law}" for c, law in zip(plan.arrivals, plan.arrival_laws))
            lines.append(f"Control slots {plan.controlled_sensors}, origin {plan.origin}; arrivals [{laws}].")
        for a in plan.alternatives:
            terms = f"now {a.immediate:.6g} + next {a.continuation:.6g}"
            if plan.projection != "action split":
                terms += f" + pull {a.pull:.6g} = {a.optimistic:.6g}"
            if a.fixed is not None:
                terms += f" vs fixed {a.fixed:.6g} + information {a.option:.6g} = {a.fixed + a.option:.6g}"
            lines.append(f"  {a.action}: {terms} -> {a.score:.6g} ({a.route})")
        return "\n".join(lines)
