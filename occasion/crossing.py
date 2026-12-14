"""One controller for immediate and conditional delayed credit.

Use ordinary sensor & return predictions until the selected command
predicts a later visit. A strong arrival account can pool values across
origins. It may not override a helpful, learned earlier mark.
"""

from collections import deque
from dataclasses import dataclass
from math import log, sqrt

from graph_agent.revisit import RevisitAgent, RevisitDecision, _ties

from journey.controller import Map, Memory, Vote, suffix
from occasion.agent import Decision, Fork


@dataclass(frozen=True, slots=True)
class Choice:
    ordinary: RevisitDecision
    actual: RevisitDecision | Decision | Vote
    role: str
    transition: float
    arrival: float

    @property
    def action(self):
        return self.actual.action

    @property
    def scores(self):
        return self.actual.scores

    @property
    def recheck(self):
        if isinstance(self.actual, Decision):
            before = tuple(v - b for v, b in zip(self.scores, self.actual.premium, strict=True))
            return not set(_ties(before)).intersection(_ties(self.scores))
        return self.actual.recheck

    def explain(self):
        return (
            f"{self.role}, plain proposal was {self.ordinary.action}. "
            f"Next-reading support {self.transition:+.2f}, arrival advantage {self.arrival:+.2f}.\n"
            + self.actual.explain()
        )


class CrossingAgent(RevisitAgent):
    """Retain the original step/learn interface and one actual command.

    The immediate transition table is already in RevisitAgent. Reuse it.
    Only fork credits and entry-vs-exit predictions need extra histories.
    For the sparse branch keep estimates separate, without pooled backoff.
    """

    def __init__(self, n_inputs, n_actions, value_index, seed=0, *, price=0.04, retention=0.95):
        super().__init__(n_inputs, n_actions, value_index, seed, price=price, retention=retention)
        self.trail = deque(maxlen=32)
        self.forks = {}
        self.n = len(self.views.actions)
        self.arrival = 0.0
        self.enter = {}
        self.leave = {}
        self.next_frame = None

    def choose(self, scores):
        options = _ties(scores)
        return options[0] if len(options) == 1 else self.rng.choice(options)

    def compare(self, f, fork):
        site = self.sites[f]
        motion = fork.influence.graph() is not None
        ticket = fork.active(True) if motion else None
        conditioned = ticket is not None and ticket[3] is not None and ticket[1] > 0
        if not conditioned and min(site.log_odds, self.arrival) > log(9):
            # Map.propose only reads exits, count, log_odds: precisely
            # those maintained by the parent site. Do not copy the graph.
            missed = fork.credits["here"].pooled.row.missed if fork.credits else [0] * self.n
            offer = Map.propose(site, self.enter, self.events, self.price, missed)
            return "arrival", Vote(self.choose(offer.scores), "arrival", offer, self.arrival)
        if ticket is None:
            return "ordinary", self.last_decision
        slot, gain, row, mark, _ = ticket
        local = tuple(row.rate(a) for a in range(self.n))
        premium = tuple(self.price * sqrt(n) for n in row.missed)
        action = self.choose(tuple(p + b for p, b in zip(local, premium, strict=True)))
        return "excursion", Decision(
            action, f, slot, mark, mark in fork.previous, gain, local, (0.0,) * self.n, premium
        )

    def step(self, x):
        if self.next_frame is not None and self._frame(x) != self.next_frame:
            raise ValueError("Start from the observation just received")
        super().step(x)
        f, _, readings = self.pending
        if f not in self.forks:
            self.forks[f] = Fork(self.n)
        fork = self.forks[f]
        fork.settle(suffix(self.trail, f), self.retention, marks=True, focus=True)
        role, chosen = self.compare(f, fork)
        self.last_decision = Choice(self.last_decision, chosen, role, self.sites[f].log_odds, self.arrival)
        self.pending = f, chosen.action, readings
        return chosen.action

    def learn(self, y):
        if self.pending is None:
            raise RuntimeError("No previous command")
        f, a, _ = self.pending
        t = self._frame(y)
        reward = float(y[self.index])
        if f not in self.leave:
            self.leave[f] = Memory(self.retention)
        if t not in self.enter:
            self.enter[t] = Memory(self.retention)
        self.arrival += self.enter[t].pay(self.events, reward) - self.leave[f].pay(self.events, reward)
        self.trail.append((f, a, reward))
        self.next_frame = t
        super().learn(y)
