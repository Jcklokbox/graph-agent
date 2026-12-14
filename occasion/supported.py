"""Let a learned mark challenge a context-free route, not erase the route map."""

from dataclasses import dataclass
from math import sqrt

from graph_agent.revisit import _ties

from journey.controller import suffix
from journey.linked import Comparison, LinkedAgent
from occasion.agent import Decision, Fork


@dataclass(frozen=True, slots=True)
class SupportedChoice:
    regular: Comparison
    remembered: Decision

    @property
    def action(self):
        return self.remembered.action

    @property
    def scores(self):
        return self.remembered.scores

    @property
    def recheck(self):
        before = tuple(p + b for p, b in zip(self.remembered.local, self.remembered.borrowed, strict=True))
        return not set(_ties(self.scores)).intersection(_ties(before))

    def explain(self):
        return (
            f"Remembered event beat pooling and a sign-aware forecast without commands "
            f"(gain {self.remembered.support:+.3f}). Route/sensor proposal: {self.regular.action}.\n"
            + self.remembered.explain()
        )


class SupportedAgent(LinkedAgent):
    """Retain route sharing unless a split beats both unsplit and passive predictions.

    The comparison is paid for by forecasting actual moves. No duplicate
    learning from the discarded recommendation. No check for a task name,
    input width, known lamp or location in an externally given schedule.
    """

    def __init__(self, n_inputs, n_actions, value_index, seed=0, *, price=0.04, retention=0.95):
        super().__init__(n_inputs, n_actions, value_index, seed, price=price, retention=retention)
        self.tickets = {}
        self.n = len(self.views.actions)

    def step(self, x):
        normal = super().step(x)
        f, _, readings = self.pending
        if f not in self.tickets:
            self.tickets[f] = Fork(self.n)
        ticket = self.tickets[f]
        ticket.settle(suffix(self.motor.trail, f), self.retention, marks=True, focus=True)
        if not ticket.credits:
            return normal
        slot, gain, row, mark, pool = ticket.active(True)
        # A nonempty mark already means its split outpredicted the
        # pooled command row after paying for the predicate search.
        # Positive gain means it ALSO beat a control allowed the marks.
        if mark is None or gain <= 0:
            return normal
        options = range(self.n)
        local = tuple(row.rate(a) for a in options)
        back = tuple((1 - row.survival[a]) * (pool.rate(a) - 0.5) for a in options)
        premium = tuple(self.price * sqrt(m) for m in row.missed)
        best = _ties(tuple(local[a] + back[a] + premium[a] for a in options))
        a = best[0] if len(best) == 1 else self.rng.choice(best)
        claim = Decision(a, f, slot, mark, mark in ticket.previous, gain, local, back, premium)
        self.last_decision = SupportedChoice(self.last_decision, claim)
        self.pending = f, a, readings
        self.motor.accept(f, a)
        return a
