"""One online controller; the inherited choice is tentative until credit is assigned.

Nothing in this file asks which task, observation class or time window it is in.
The two predictions are computed before payment and updated on the same real move.
"""

from dataclasses import dataclass
from math import exp, log

from graph_agent.revisit import RevisitAgent, _ties

from journey.controller import RouteAgent, Vote


def use_delayed_estimate(book, basis):
    """Observed motion gives prior odds of 9:1 rather than 1:9.

    Can the departure predict a later outcome better than a pooled guess?
    Contrast the average evidence across eligible payment alignments with
    the stronger of an immediate estimate and a neutral account. The paths
    overlap: this is a decision rule, not a calibrated posterior.
    """
    motion = basis in ("link", "arrival")
    direct = book.bills.get("now")
    if direct is None or basis == "local":
        return motion
    delayed = [0.0]
    for key, bill in book.bills.items():
        common = not isinstance(key, tuple) or bill.count * 2 > book.visits
        if key != "now" and common:
            delayed.append(bill.support)
    peak = max(delayed)
    later = peak + log(sum(exp(s - peak) for s in delayed) / len(delayed))
    earlier = max(0.0, direct.support)
    return later - earlier > (-log(9) if motion else log(9))


@dataclass(frozen=True)
class Comparison:
    action: int
    motor: Vote | None
    ordinary: object

    @property
    def chosen(self):
        return self.motor if self.motor else self.ordinary

    @property
    def scores(self):
        return self.chosen.scores

    @property
    def recheck(self):
        return self.chosen.recheck

    def explain(self):
        if self.motor is None:
            return "Ordinary account.\n" + self.ordinary.explain()
        return (
            f"Route account; the ordinary account proposed {self.ordinary.action}.\n"
            + self.motor.explain()
        )


class _RouteCredit(RouteAgent):
    def recommend(self, f):
        if self.pending is not None:
            raise RuntimeError("Previous departure not accounted for")
        if self.next_frame is not None and f != self.next_frame:
            raise ValueError("The next step must start at the observed arrival")
        name, quote = self.propose(f)
        if not use_delayed_estimate(self.origin[f], name):
            return None
        ties = _ties(quote.scores)
        a = ties[0] if len(ties) == 1 else self.rng.choice(ties)
        return Vote(a, name, quote, self.arrival)

    def accept(self, f, action):
        # Keep only the action the controller will actually send.
        self.pending = f, action


class LinkedAgent(RevisitAgent):
    """Preserve sensor pooling and cue memory unless observed effects justify transfer."""

    def __init__(self, n_inputs, n_actions, value_index, seed=0, *, price=0.04, retention=0.95):
        super().__init__(n_inputs, n_actions, value_index, seed, price=price, retention=retention)
        self.motor = _RouteCredit(
            n_inputs, n_actions, value_index, seed, price=price, retention=retention
        )

    def step(self, x):
        # Reject a mismatched stream before updating either account.
        if self.pending is not None:
            raise RuntimeError("Learn the previous consequence first")
        f = self._frame(x)
        if self.motor.next_frame is not None and f != self.motor.next_frame:
            raise ValueError("The next step must start at the observed arrival")
        ordinary = super().step(x)
        advice = self.motor.recommend(f)
        action = ordinary if advice is None else advice.action
        self.last_decision = Comparison(action, advice, self.last_decision)
        _, _, cues = self.pending
        self.pending = f, action, cues
        self.motor.accept(f, action)
        return action

    def learn(self, y):
        super().learn(y)
        self.motor.learn(y)
