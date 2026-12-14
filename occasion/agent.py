"""When the same observation hides two jobs, test the previous excursion.

No supplied cue, place, phase or payoff time. A return to the same reading
closes one paid excursion. Does the presence of an earlier reading predict
the relative value of commands, not just the ambient payout?
"""

from collections import deque
from dataclasses import dataclass
from math import exp, log, sqrt
from operator import index
from random import Random

from graph_agent.revisit import _Claim, _evidence, _ties

from journey.controller import Ledger, suffix


@dataclass(frozen=True, slots=True)
class Decision:
    action: int
    source: tuple
    slot: str
    mark: tuple | None
    present: bool
    support: float
    local: tuple
    borrowed: tuple
    premium: tuple

    @property
    def scores(self):
        return tuple(a + b + c for a, b, c in zip(self.local, self.borrowed, self.premium, strict=True))

    def explain(self):
        hint = "" if self.mark is None else f"; {self.mark} earlier: {self.present}"
        note = [f"At {self.source} choose {self.action}. Account: {self.slot}{hint}."]
        for a, score in enumerate(self.scores):
            note.append(
                f"{a}: forecast {self.local[a]:.3f}, backoff {self.borrowed[a]:+.3f}, exploration {self.premium[a]:+.3f} = {score:.3f}"
            )
        return "\n".join(note)


class Predictor:
    """Accumulate pre-update predictive gain over a common no-action forecast."""

    def __init__(self, n):
        self.row = _Claim(n)
        self.support = 0.0

    def observe(self, a, r, base, retention):
        self.support += log(_evidence(self.row.rate(a), r) / base)
        self.row.visit(a, r, retention)


class Invoice:
    """Same candidate mark on *both* sides of the comparison.

    A light can forecast a high payout without the command causing it.
    Charge the best action account against no-action accounts allowed
    to see the very same light. All scores are descriptive, not proofs
    of interventions on unchosen alternatives.
    """

    def __init__(self, n):
        self.n = n
        self.null = _Claim(1)
        self.pooled = Predictor(n)
        self.split = {}

    def enter(self, seen, a, r, retention):
        base = _evidence(self.null.rate(0), r)
        self.null.visit(0, r, retention)
        self.pooled.observe(a, r, base, retention)
        for k in seen:
            if k not in self.split:
                self.split[k] = tuple((Predictor(1), Predictor(self.n)) for _ in range(2))
        for k, pair in self.split.items():
            ambient, active = pair[k in seen]
            ambient.observe(0, r, base, retention)
            active.observe(a, r, base, retention)

    def price(self, seen, condition):
        # The unsplit prediction and the family of splits have equal
        # prior weight; divide the latter across observed predicates.
        gain, row, mark = self.pooled.support, self.pooled.row, None
        cost = log(len(self.split)) if self.split else 0.0
        rivals = [0.0]
        for k, pair in self.split.items():
            score = sum(on.support for off, on in pair) - cost
            if score > gain:
                gain, row, mark = score, pair[k in seen][1].row, k
            if condition:
                rivals.append(sum(off.support for off, on in pair) - cost)
        peak = max(rivals)
        common = peak + log(sum(exp(s - peak) for s in rivals))
        return gain - common, row, mark, self.pooled.row


class Fork:
    """Same first-visit contrast as the previous specialist; no hand-picked lag."""

    def __init__(self, n):
        self.n = n
        self.influence = Ledger(n)
        self.previous = ()
        self.credits = {}

    def settle(self, trip, retention, marks, focus):
        if not trip:
            self.previous = ()
            return
        first = {}
        for i in range(1, len(trip)):
            first.setdefault(trip[i][0], i)
        _, a, _ = trip[0]
        where = self.influence.focus(a, first)
        if focus:
            terms = {"here": 0, "last": -1, "enter": max(0, where - 1), "leave": where}
        else:
            terms = {"here": 0, "last": -1, "second": min(1, len(trip) - 1), "third": min(2, len(trip) - 1)}
        for term, j in terms.items():
            if term not in self.credits:
                self.credits[term] = Invoice(self.n)
            self.credits[term].enter(self.previous, a, trip[j][2], retention)
        self.previous = tuple(first) if marks else ()

    def active(self, condition):
        if not self.credits:
            return None
        prices = ((term, *book.price(self.previous, condition)) for term, book in self.credits.items())
        term, support, row, mark, all_rows = max(prices, key=lambda v: v[1])
        return term, support, row, mark, all_rows


class OccasionAgent:
    """Sparse event memory. No prebuilt sensory grouping, frame name or indicated lag."""

    def __init__(
        self,
        n_inputs,
        n_actions,
        value_index,
        seed=0,
        *,
        price=0.04,
        retention=0.95,
        marks=True,
        condition=True,
        borrow=True,
        focus=True,
    ):
        size, self.n, self.v = map(index, (n_inputs, n_actions, value_index))
        if not 2 <= size <= 17 or not 2 <= self.n <= 16 or not 0 <= self.v < size:
            raise ValueError("Expected 1..16 binary sensors, 2..16 actions and a valid reward index")
        if not 0 <= price <= 1 or not 0 <= retention <= 1:
            raise ValueError("Invalid price or retention")
        self.d = size - 1
        self.random = Random(index(seed))
        self.price, self.retention = float(price), float(retention)
        self.marks, self.condition, self.borrow, self.focus = marks, condition, borrow, focus
        self.past = deque(maxlen=32)
        self.forks = {}
        self.next_frame = self.pending = self.last_decision = None

    def frame(self, x):
        if len(x) != self.d + 1 or not 0 <= x[self.v] <= 1:
            raise ValueError("Expected one bounded reward in a complete frame")
        bits = tuple(v for j, v in enumerate(x) if j != self.v)
        if any(v not in (0, 1) for v in bits):
            raise ValueError("Expected binary readings")
        return tuple(map(int, bits))

    def step(self, x):
        if self.pending is not None:
            raise RuntimeError("Learn the previous outcome first")
        f = self.frame(x)
        if self.next_frame is not None and f != self.next_frame:
            raise ValueError("Start from the observation just received")
        if f not in self.forks:
            self.forks[f] = Fork(self.n)
        fork = self.forks[f]
        fork.settle(suffix(self.past, f), self.retention, self.marks, self.focus)
        proposal = fork.active(self.condition)
        scores, bonus = (0.5,) * self.n, (0.0,) * self.n
        term, mark, power, back = "unseen", None, 0.0, (0.0,) * self.n
        actions = range(self.n)
        if proposal is not None:
            term, power, row, mark, pool = proposal
            scores = tuple(row.rate(a) for a in actions)
            if mark is not None and self.borrow:
                # A missed confirmation in one context can fall back to
                # that command's actual experience in all contexts.
                back = tuple((1 - row.survival[a]) * (pool.rate(a) - 0.5) for a in actions)
            bonus = tuple(self.price * sqrt(row.missed[a]) for a in actions)
        scores_with_age = tuple(scores[a] + back[a] + bonus[a] for a in actions)
        ties = _ties(scores_with_age)
        a = ties[0] if len(ties) == 1 else self.random.choice(ties)
        self.last_decision = Decision(a, f, term, mark, mark in fork.previous, power, scores, back, bonus)
        self.pending = f, a
        return a

    def learn(self, y):
        if self.pending is None:
            raise RuntimeError("No previous command")
        to = self.frame(y)
        f, a = self.pending
        r = float(y[self.v])
        self.past.append((f, a, r))
        self.next_frame = to
        self.pending = None
