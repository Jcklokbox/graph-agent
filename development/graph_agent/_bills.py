"""Account once for each observed bill, and ask whether an earlier event matters.

All comparisons are pre-payment predictions. They are useful for choosing
which quote to trust, not independent samples or formal causal tests.
"""

from dataclasses import dataclass
from math import exp, hypot, lgamma, log, sqrt

from .revisit import _Claim, _evidence, _ties


def probability(log_odds):
    return 1.0 / (1.0 + exp(-log_odds)) if log_odds > 0 else exp(log_odds) / (1.0 + exp(log_odds))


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


def adverse(estimate, average):
    """Offer external encouragement only against an experienced loss.

    Local successes already retain the benefit of their stationary
    forecast. Counting another occasion's higher price as well can
    make the same failed comparison recur after every few visits.
    The reference is mean income per step, not a task-specific cutoff.
    """
    return estimate < average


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


def calibrate(readings, keys):
    """One resolution per group of distinct reachable destinations.

    For a destination with effective successes w in n trials:
      B = w (1 − w/n)   bounds the total dispersion at the observed mean;
      B − sum r(1−r)    is the observed dispersion of the paid grades.
    Add the same quarter-observation regularizer as _Claim once per
    instrument. Never combine raw prices between destinations. Do not
    turn a noisy route into a deterministic one on a quiet neighbour's
    evidence: keep at least its observed dispersion fraction.
    """
    parts = {}
    bound = error = 0.0
    for target in keys:
        row = readings[target].row
        w, n = row.wins[0], row.trials[0]
        if n <= 0:
            continue
        b = max(0.0, w * (1 - w / n))
        v = max(0.0, b - row.slack[0])
        parts[target] = (w, n, v / b if b > 0 else 0.0)
        bound += b
        error += v
    resolution = (0.25 + error) / (0.25 + bound)
    result = {}
    for key, (w, n, own) in parts.items():
        h = max(own, resolution)
        result[key] = (w + 0.5 * h) / (n + h)
    return result


def log_total(values):
    high = max(values)
    return high + log(sum(exp(v - high) for v in values))


@dataclass(frozen=True, slots=True)
class MarkQuote:
    slot: str
    mark: tuple
    present: bool
    gain: float
    local: tuple
    stationary: tuple
    peer: tuple
    pooled: tuple
    stale: tuple
    age: tuple
    check: tuple
    average: float
    eligible: tuple

    @property
    def fallback(self):
        return tuple(
            v * (max(0.5, s, p if permitted else 0.5) - 0.5)
            for v, s, p, permitted in zip(
                self.stale, self.stationary, self.pooled, self.eligible, strict=True
            )
        )

    @property
    def before_check(self):
        return tuple(x + y for x, y in zip(self.local, self.fallback, strict=True))

    @property
    def allowance(self):
        """One invitation can pay for delaying checks of *other* stale actions.

        Premium squared is measured in missed-opportunity units times
        price squared. Withdraw no more of it than is available on other
        arms; those ages are not reset, and no reward is transferred.
        This allocates checking pressure, not money or posterior variance.
        """
        reserve = sum(t * t for t, c in zip(self.age, self.check, strict=True) if not c)
        if not reserve or not any(self.check):
            return self.age
        debit = sum(c * c for c in self.check)
        factor = sqrt(max(0.0, 1.0 - debit / reserve))
        return tuple(t if c else t * factor for t, c in zip(self.age, self.check, strict=True))

    @property
    def scores(self):
        offers = zip(self.before_check, self.allowance, self.check, strict=True)
        return tuple(v + hypot(t, c) for v, t, c in offers)

    @property
    def recheck(self):
        return not set(_ties(self.scores)).intersection(_ties(self.before_check))

    def explain(self):
        lines = [
            f"Prior trip contained {self.mark}: {self.present}. Bill {self.slot}; margin {self.gain:+.3f}.",
            f"Income per paid step: {self.average:.3f}.",
        ]
        for j, score in enumerate(self.scores):
            lines.append(
                f"{j}: local {self.local[j]:.3f}, fallback {self.fallback[j]:+.3f} "
                f"(stale {self.stale[j]:.3f}, old {self.stationary[j]:.3f}, peer {self.peer[j]:.3f}, "
                f"pooled {self.pooled[j]:.3f}, eligible {self.eligible[j]}); "
                f"bonus hypot(age {self.age[j]:.3f} → {self.allowance[j]:.3f}, "
                f"peer {self.check[j]:.3f}); total {score:.3f}."
            )
        return "\n".join(lines)


class Bill:
    """One pooled action row and one no-action row per payment alignment.

    A row can optionally also challenge a pooled forecast using a marker
    from the preceding trip. Markers are discovered from readings. Charge
    the challenger for searching among all markers, and require it to beat
    an ordinary action row, passive forecasts also seeing the markers,
    and the sensory prediction made just before the particular purchase.
    """

    def __init__(self, n):
        self.personal = _Claim(n)
        self.shared = _Claim(1)
        self.support = self.sensory = 0.0
        self.count = 0
        self.by_mark = {}

    def observe(self, action, value, retention, marks, forecast):
        base = _evidence(self.shared.rate(0), value)
        yes = _evidence(self.personal.rate(action), value)
        resolution = self.personal.strength
        self.support += log(yes / base) / resolution
        self.sensory += log(_evidence(forecast, value) / base) / resolution
        self.personal.visit(action, value, retention)
        self.shared.visit(0, value, retention)
        self.count += 1
        for key in marks:
            if key not in self.by_mark:
                n = len(self.personal.wins)
                self.by_mark[key] = tuple((Forecast(_Claim(1)), Forecast(RenewingRow(n))) for _ in range(2))
        for key, sides in self.by_mark.items():
            passive, active = sides[key in marks]
            passive.observe(0, value, base, retention, resolution)
            active.observe(action, value, base, retention, resolution)

    def split(self):
        gain, chosen = self.support, None
        fee = log(len(self.by_mark)) if self.by_mark else 0
        rivals = [0.0]
        for key, sides in self.by_mark.items():
            price = sum(on.gain for off, on in sides) - fee
            rivals.append(sum(off.gain for off, on in sides) - fee)
            if price > gain:
                gain, chosen = price, key
        rival = log_total(rivals)
        if chosen is not None:
            rival = log_total((rival, self.support, self.sensory))
        return gain - rival, chosen

    def quote(self, slot, key, seen, gain, price, average):
        # The other side nominates a check; if the split ceased to
        # matter, the pooled account (not the other side alone) would
        # price a stale claim. Neither supplies a local observation.
        sides = self.by_mark[key]
        row, peer = sides[seen][1].row, sides[not seen][1].row
        actions = range(len(row.wins))
        estimates = tuple(row.estimate(j) for j in actions)
        eligible = tuple(adverse(x, average) for x in estimates)
        return MarkQuote(
            slot,
            key,
            seen,
            gain,
            tuple(row.rate(j) for j in actions),
            estimates,
            tuple(peer.rate(j) for j in actions),
            tuple(self.personal.rate(j) for j in actions),
            tuple(1 - s for s in row.survival),
            tuple(price * sqrt(m) for m in row.missed),
            tuple(warrant(row, peer, j) if eligible[j] else 0.0 for j in actions),
            average,
            eligible,
        )
