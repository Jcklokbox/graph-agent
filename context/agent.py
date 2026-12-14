"""Online, paid reassessment of a choice under an earlier cue.

Earlier observations are candidates, never supplied context identifiers.
A command that is good elsewhere can buy a local *check*, not a reward
or a permanent change of preference. Only feedback on the actual choice
renews the local account. No stream identity, date or future event enters.
"""

from dataclasses import dataclass
from math import exp, hypot, lgamma, log, sqrt

from graph_agent.revisit import _Claim, _evidence, _ties

from journey.controller import probability, suffix
from journey.linked import Comparison, LinkedAgent


def _log_beta(x, y):
    return lgamma(x) + lgamma(y) - lgamma(x + y)


class RenewingRow(_Claim):
    """Estimate a dormant action by mixing two *means*, not two counts.

    With n old bills, meter scale h and posterior persistence p, match
    p * old-updated + (1-p) * fresh-updated. This retains a fraction
    p(1+h)/(1+h+(1-p)n) of the old observations. Keeping fraction p
    of a large count instead can erase a surprising new result.

    We estimate h from the observed within-action spread as in Revisit.
    Fractional v/h,(1-v)/h are effective successes and failures for a
    graded observation v. This is a working score, not a sensor law.
    Compression matches one mean at the *pre-update* scale; it does not
    propagate a full posterior. The 32-observation cap still applies.
    """

    def keep(self, a, value):
        s, n, h = self.survival[a], self.trials[a], self.strength
        if s in (0, 1) or not n:
            return s
        hits, misses = value / h, (1 - value) / h
        x, y = 0.5 + self.wins[a] / h, 0.5 + (n - self.wins[a]) / h
        old = _log_beta(x + hits, y + misses) - _log_beta(x, y)
        new = _log_beta(0.5 + hits, 0.5 + misses) - _log_beta(0.5, 0.5)
        p = probability(log(s / (1 - s)) + old - new)
        return p * (1 + h) / (1 + h + (1 - p) * n)

    def visit(self, a, value, retention):
        for j in range(len(self.wins)):
            if j != a:
                self.survival[j] *= retention
                self.missed[j] += 1
        keep = min(self.keep(a, value), 32 / (self.trials[a] + 1))
        self.wins[a] = keep * self.wins[a] + value
        self.trials[a] = keep * self.trials[a] + 1
        self.slack[a] = keep * self.slack[a] + value * (1 - value)
        self.survival[a] = 1.0
        self.missed[a] = 0
        bound = sum(w * (1 - w / n) for w, n in zip(self.wins, self.trials, strict=True) if n)
        self.strength = 1 - min(sum(self.slack), bound) / (0.25 + bound)


def warrant(row, peer, action):
    """One-sided uncertainty about whether a *choice* transfers.

    Do not encourage an action just because all bills were higher
    elsewhere. Use only its margin over the next-best alternative
    there, further limited by its advantage over local experience.
    A paid local check makes this pressure zero on the next visit.
    """
    s = row.survival[action]
    runner = max(peer.estimate(j) for j in range(len(row.wins)) if j != action)
    lead = max(0, peer.estimate(action) - max(runner, row.estimate(action)))
    return sqrt(s * (1 - s)) * peer.survival[action] * lead


class Forecast:
    """Pre-update predictive gain, in nats, over a common no-action row."""

    def __init__(self, row):
        self.row, self.gain = row, 0.0

    def observe(self, action, value, base, retention, scale):
        self.gain += log(_evidence(self.row.rate(action), value) / base) / scale
        self.row.visit(action, value, retention)


class Bill:
    """Compare pooling with both sides of each remembered split."""

    def __init__(self, n, row_type, scale=False):
        self.n, self.row_type, self.scale = n, row_type, scale
        self.base = _Claim(1)
        self.common = Forecast(_Claim(n))
        self.by_mark = {}

    def add(self, seen, action, value, retention):
        base = _evidence(self.base.rate(0), value)
        scale = self.common.row.strength if self.scale else 1.0
        self.base.visit(0, value, retention)
        self.common.observe(action, value, base, retention, scale)
        for key in seen:
            if key not in self.by_mark:
                self.by_mark[key] = tuple(
                    (Forecast(_Claim(1)), Forecast(self.row_type(self.n))) for _ in range(2)
                )
        for key, sides in self.by_mark.items():
            passive, active = sides[key in seen]
            passive.observe(0, value, base, retention, scale)
            active.observe(action, value, base, retention, scale)

    def compare(self, seen):
        gain, chosen = self.common.gain, None
        fee = log(len(self.by_mark)) if self.by_mark else 0
        rivals = [0.0]
        for key, sides in self.by_mark.items():
            price = sum(on.gain for off, on in sides) - fee
            rivals.append(sum(off.gain for off, on in sides) - fee)
            if price > gain:
                gain, chosen = price, key
        peak = max(rivals)
        passive = peak + log(sum(exp(v - peak) for v in rivals))
        if self.scale and chosen is not None:
            passive += (
                log(1 + exp(self.common.gain - passive))
                if self.common.gain <= passive
                else self.common.gain - passive + log(1 + exp(passive - self.common.gain))
            )
        return gain - passive, chosen

    def rows(self, key, present):
        sides = self.by_mark[key]
        return sides[present][1].row, sides[not present][1].row, self.common.row


def _location(ledger, a, trip):
    """Read the very same first-visit contrast already counted by the motor."""
    first = {}
    for j in range(1, len(trip)):
        first.setdefault(trip[j][0], j)
    if not first:
        return 0, ()
    taken = ledger.by_action[a]
    n = ledger.count[a]

    def lift(frame):
        same = (taken[frame] + 0.5) / (n + 1)
        other = (ledger.all[frame] - taken[frame] + 0.5) / (ledger.visits - n + 1)
        return same - other

    return first[max(first, key=lift)], tuple(first)


class Excursion:
    """Use one real trip for competing alignments, not four extra observations."""

    def __init__(self, n, row_type, scale):
        self.scale = scale
        self.bills = {key: Bill(n, row_type, scale) for key in ("here", "last", "enter", "leave")}
        self.previous = ()

    def settle(self, trip, ledger, retention):
        if not trip:
            self.previous = ()
            return
        a = trip[0][1]
        point, marks = _location(ledger, a, trip)
        indices = 0, -1, max(0, point - 1), point
        for book, j in zip(self.bills.values(), indices, strict=True):
            book.add(self.previous, a, trip[j][2], retention)
        self.previous = marks

    def lead(self):
        rated = ((k, *book.compare(self.previous)) for k, book in self.bills.items())
        k, gain, key = max(rated, key=lambda x: x[1])
        return k, gain - (log(len(self.bills)) if self.scale else 0), key


@dataclass(frozen=True, slots=True)
class Marked:
    slot: str
    mark: tuple
    present: bool
    gain: float
    local: tuple
    fallback: tuple
    age: tuple
    check: tuple

    @property
    def before_check(self):
        return tuple(x + y for x, y in zip(self.local, self.fallback, strict=True))

    @property
    def scores(self):
        return tuple(x + hypot(y, z) for x, y, z in zip(self.before_check, self.age, self.check, strict=True))


@dataclass(frozen=True, slots=True)
class Choice:
    action: int
    ordinary: Comparison
    marked: Marked | None

    @property
    def scores(self):
        return self.ordinary.scores if self.marked is None else self.marked.scores

    @property
    def ties(self):
        return _ties(self.scores)

    @property
    def recheck(self):
        if self.marked is None:
            return self.ordinary.recheck
        return not set(self.ties).intersection(_ties(self.marked.before_check))

    def explain(self):
        if self.marked is None:
            return self.ordinary.explain()
        m = self.marked
        lines = [
            (
                f"Choose {self.action}; previous trip contained {m.mark}: {m.present}. "
                f"Bill {m.slot}; margin {m.gain:+.3f}. Ordinary proposal {self.ordinary.action}."
            )
        ]
        for j, score in enumerate(self.scores):
            lines.append(
                f"{j}: local {m.local[j]:.3f}, pooled fallback {m.fallback[j]:+.3f}, "
                f"bonus hypot(age {m.age[j]:.3f}, other context {m.check[j]:.3f}); total {score:.3f}."
            )
        return "\n".join(lines)


class ContextAgent(LinkedAgent):
    """One step and one learning update. No free local or remote trials."""

    def __init__(
        self,
        n_inputs,
        n_actions,
        value_index,
        seed=0,
        *,
        price=0.04,
        retention=0.95,
        renewal=True,
        borrowing=True,
        scale=False,
    ):
        super().__init__(n_inputs, n_actions, value_index, seed, price=price, retention=retention)
        self.trips = {}
        self.n = len(self.views.actions)
        self.row_type = RenewingRow if renewal else _Claim
        self.borrowing, self.scale = borrowing, scale

    def _conditional(self, account):
        slot, gain, key = account.lead()
        if gain <= 0 or key is None:
            return None
        present = key in account.previous
        row, other, pool = account.bills[slot].rows(key, present)
        actions = range(self.n)
        return Marked(
            slot,
            key,
            present,
            gain,
            tuple(row.rate(a) for a in actions),
            tuple((1 - row.survival[a]) * (pool.rate(a) - 0.5) for a in actions),
            tuple(self.price * sqrt(m) for m in row.missed),
            tuple(warrant(row, other, a) if self.borrowing else 0.0 for a in actions),
        )

    def step(self, x):
        action = super().step(x)
        f, _, readings = self.pending
        if f not in self.trips:
            self.trips[f] = Excursion(self.n, self.row_type, self.scale)
        ob = self.trips[f]
        trip = suffix(self.motor.trail, f)
        ob.settle(trip, self.motor.origin[f], self.retention)
        offer = self._conditional(ob) if trip else None
        if offer is not None:
            ties = _ties(offer.scores)
            action = ties[0] if len(ties) == 1 else self.rng.choice(ties)
        prior = self.last_decision
        self.last_decision = Choice(action, prior, offer)
        self.pending = f, action, readings
        self.motor.accept(f, action)
        return action
