"""Recheck decisions from anonymous binary sensors and bounded payoffs.

Experimental, not a dispatch rule for Agent. A sensor projection estimates
which visits are interchangeable. A site tests that prediction against a
remembered bit and against transitions after the last choice here.
"""

from dataclasses import dataclass
from itertools import combinations, permutations
from math import comb, exp, log, sqrt
from operator import index
from random import Random


@dataclass(frozen=True, slots=True)
class RevisitDecision:
    """A snapshot of the actual comparison, made before feedback."""

    action: int
    forecast: tuple[float, ...]
    on_return: tuple[float, ...]
    via_motion: tuple[float, ...]
    revisit: tuple[float, ...]
    without_age: tuple[float, ...]
    projection: tuple[int, ...]
    grouping: str
    target: int | None
    support: float
    missed: tuple[int, ...]
    memory_votes: tuple[float, float, float]

    @property
    def before_revisit(self):
        return tuple(
            x + y + z for x, y, z in zip(self.forecast, self.on_return, self.via_motion, strict=True)
        )

    @property
    def scores(self):
        return tuple(x + y for x, y in zip(self.before_revisit, self.revisit, strict=True))

    @property
    def ties(self):
        return _ties(self.scores)

    @property
    def before_clock(self):
        """Keep model disagreement; remove only the explicit age term."""
        return tuple(v + d for v, d in zip(self.before_revisit, self.without_age, strict=True))

    @property
    def recheck(self):
        """Would just removing the age price reverse this choice?"""
        return not set(self.ties).intersection(_ties(self.before_clock))

    def explain(self):
        rows = [f"Choose {self.action}. Scores compare actions, not payouts."]
        for i, v in enumerate(self.scores):
            rows.append(
                f"{i}: now {self.forecast[i]:.3f}, on return {self.on_return[i]:+.3f}, "
                f"motion {self.via_motion[i]:+.3f}, disagreement {self.without_age[i]:+.3f}, "
                f"age {self.revisit[i] - self.without_age[i]:+.3f} = {v:.3f}."
            )
        normal, cue, carry = self.memory_votes
        detail = f" vs action {self.target}" if self.target is not None else ""
        rows.append(
            f"Leading {self.grouping} {self.projection}{detail} ({self.support:.1%}), missed opportunities {self.missed}. "
            f"Votes: ordinary {normal:.1%}, earlier cue {cue:.1%}, previous choice {carry:.1%}."
        )
        return "\n".join(rows)


def _ties(scores):
    best = max(scores)
    return tuple(i for i, score in enumerate(scores) if best - score <= 1.0e-12)


def _evidence(p, r):
    # For fractional rewards this is the exponential of the negative
    # binary cross-entropy, not a claim that the reward law is Bernoulli.
    return p**r * (1.0 - p) ** (1.0 - r)


def _revise(weights, prior, probabilities, reward):
    mass = [w * _evidence(p, reward) for w, p in zip(weights, probabilities, strict=True)]
    total = sum(mass)
    return [0.995 * x / total + 0.005 * p for x, p in zip(mass, prior, strict=True)]


class _Row:
    """Only observations add mass. An untried arm drifts back toward neutral."""

    __slots__ = ("missed", "trials", "wins")

    def __init__(self, n):
        self.wins = [0.0] * n
        self.trials = [0.0] * n
        self.missed = [0] * n

    def rate(self, a):
        return (self.wins[a] + 0.5) / (self.trials[a] + 1.0)

    def visit(self, a, reward, retention, amount=1):
        for j, n in enumerate(self.trials):
            if a == j:
                active = min(1.0, 32.0 / (n + 1)) ** amount
                self.wins[j] = active * self.wins[j] + amount * reward
                self.trials[j] = active * n + amount
                self.missed[j] = 0
            else:
                self.wins[j] *= retention**amount
                self.trials[j] *= retention**amount
                self.missed[j] += amount


class _Claim(_Row):
    """Old evidence may still apply, or the option may have changed.

    A missed opportunity is neither a success nor a failure. The first
    subsequent *paid* observation can support or contradict persistence.
    Keep the corresponding fraction of old counts before adding it. This
    compresses a two-component predictive mixture into one row; that
    compression is approximate, not exact change-point inference.
    """

    __slots__ = ("slack", "strength", "survival")

    def __init__(self, n):
        super().__init__(n)
        self.survival = [1.0] * n
        self.slack = [0.0] * n
        self.strength = 1.0

    def estimate(self, a):
        return (self.wins[a] + 0.5 * self.strength) / (self.trials[a] + self.strength)

    def rate(self, a):
        return 0.5 + self.survival[a] * (self.estimate(a) - 0.5)

    def visit(self, a, reward, retention):
        for j, prior in enumerate(self.survival):
            if j != a:
                self.survival[j] *= retention
                self.missed[j] += 1
                continue
            same = prior * _evidence(self.estimate(a), reward)
            different = (1.0 - prior) * 0.5
            keep = min(same / (same + different), 32.0 / (self.trials[a] + 1.0))
            self.wins[a] = keep * self.wins[a] + reward
            self.trials[a] = keep * self.trials[a] + 1.0
            self.missed[a] = 0
            self.survival[a] = 1.0
            self.slack[a] = keep * self.slack[a] + reward * (1.0 - reward)

        # Reliability of the meter in this context. At each action's
        # observed mean p, n*p*(1-p) bounds the sum of squared residuals.
        # Subtract sum(r*(1-r)) to recover the actual residual sum.
        # Pool within-action variances, not differences between actions.
        # One maximally variable observation guards against tiny samples.
        slack = sum(self.slack)
        self.strength = 1.0
        if slack:
            bound = sum(w * (1.0 - w / n) for w, n in zip(self.wins, self.trials, strict=True) if n)
            self.strength -= min(slack, bound) / (0.25 + bound)


class _Views:
    """Compete on paid predictions, never on a provided context name.

    Besides grouping frames by a subset of bits, try a cheap relational
    code: a bit or the contrast of two bits may distinguish offers.
    Either store separate rates by reading, or discover whether the
    same *relation to the suggested action* predicts the same payoff
    across readings. Ordinary grouping survives as a competing account.
    """

    def __init__(self, d, n):
        self.actions = range(n)
        sizes = sorted({0, 1, min(2, d), d})
        self.keys = [s for k in sizes for s in combinations(range(d), k)]
        self.tables = [{} for _ in self.keys]
        self.contrasts = [s for s in self.keys if 1 <= len(s) <= 2]
        self.by_sign = [[_Claim(n), _Claim(n)] for _ in self.contrasts]
        # With two actions both orientations produce the very same
        # partition with opposite row names. Count it just once.
        pairs = tuple(permutations(self.actions, 2)) if n > 2 else ((0, 1),)
        self.matches = [(k, pair, _Claim(2)) for k in range(len(self.contrasts)) for pair in pairs]
        # One equal share for each raw depth and one for relational
        # coding, split evenly between its two representations.
        group = 1.0 / (1.0 + len(sizes))
        self.prior = [group / comb(d, len(k)) for k in self.keys]
        self.prior.extend([0.5 * group / len(self.by_sign)] * len(self.by_sign))
        self.prior.extend([0.5 * group / len(self.matches)] * len(self.matches))
        self.weights = self.prior

    def read(self, f, price):
        self.rows = []
        for idx, table in zip(self.keys, self.tables, strict=True):
            name = tuple(f[i] for i in idx)
            if name not in table:
                table[name] = _Claim(len(self.actions))
            self.rows.append(table[name])
        signs = [sum(f[i] for i in key) % 2 for key in self.contrasts]
        self.rows.extend(row[v] for row, v in zip(self.by_sign, signs, strict=True))
        self.targets = [(pair[signs[k]], row) for k, pair, row in self.matches]
        prediction, bonus, alone = [], [], []
        for a in self.actions:
            forecasts = [row.rate(a) for row in self.rows]
            forecasts.extend(row.rate(int(a != target)) for target, row in self.targets)
            mean = sum(w * p for w, p in zip(self.weights, forecasts, strict=True))
            # Separate disagreement between compatible interpretations
            # from uncertainty due to missed visits inside each account.
            disagreement = sum(w * (p - mean) ** 2 for w, p in zip(self.weights, forecasts, strict=True))
            missed = sum(w * t for w, t in zip(self.weights, self.ages(a), strict=True))
            prediction.append(mean)
            bonus.append(sqrt(disagreement + price**2 * missed))
            alone.append(sqrt(disagreement))
        return tuple(prediction), tuple(bonus), tuple(alone)

    def ages(self, a):
        for row in self.rows:
            yield row.missed[a]
        for target, row in self.targets:
            yield row.missed[int(a != target)]

    def leading(self):
        j = self.weights.index(max(self.weights))
        if j < len(self.keys):
            return self.keys[j], "subset", None, self.weights[j], tuple(self.rows[j].missed)
        if j < len(self.rows):
            return (
                self.contrasts[j - len(self.keys)],
                "contrast",
                None,
                self.weights[j],
                tuple(self.rows[j].missed),
            )
        i = j - len(self.rows)
        target, row = self.targets[i]
        key = self.contrasts[self.matches[i][0]]
        return (
            key,
            "match",
            target,
            self.weights[j],
            tuple(row.missed[int(a != target)] for a in self.actions),
        )

    def learn(self, a, r, retention):
        values = [row.rate(a) for row in self.rows]
        values.extend(row.rate(int(a != target)) for target, row in self.targets)
        self.weights = _revise(self.weights, self.prior, values, r)
        for row in self.rows:
            row.visit(a, r, retention)
        for target, row in self.targets:
            row.visit(int(a != target), r, retention)


class _Cue:
    """Competing hypothesis: two distinct actions are preferred for two readings.

    Each assignment may be noisy or change. No particular sensor, direction
    or action label receives more prior mass than any other.
    """

    __slots__ = ("assignments", "seen", "weights")

    def __init__(self, assignments):
        self.seen = 0
        self.assignments = assignments
        self.weights = [1.0 / len(assignments)] * len(assignments)

    def active(self, b):
        return b is not None and (self.seen | (1 << b)) == 3

    def read(self, b, ordinary):
        if not self.active(b):
            return ordinary
        rates = [0.25] * len(ordinary)
        for w, pair in zip(self.weights, self.assignments):
            rates[pair[b]] += 0.5 * w
        return rates

    def learn(self, b, a, r):
        if b is None:
            return
        self.seen |= 1 << b
        high, low = _evidence(0.75, r), _evidence(0.25, r)
        u = [weight * (high if pair[b] == a else low) for weight, pair in zip(self.weights, self.assignments)]
        total = sum(u)
        # 1% chance of moving to another assignment.
        renewal = 0.01 / (len(u) - 1)
        self.weights = [0.99 * (w / total) + renewal * (1.0 - w / total) for w in u]


class _Returns:
    """Try previous action and previous action + outcome as local predictors."""

    def __init__(self, n, outcome):
        self.outcome = outcome
        self.rows = [_Row(n) for _ in range((2 if outcome else 1) * n)]

    def parts(self, a, r):
        if not self.outcome:
            return ((self.rows[a], 1.0),)
        return (self.rows[2 * a], 1.0 - r), (self.rows[2 * a + 1], r)

    def support(self):
        """Excess variation across histories after charging for the split.

        Compare outcomes of the SAME action across occupied histories.
        Under a common binary rate, each extra fitted mean typically buys
        about one unit of standardized variation from noise alone. Discounted
        and fractional observations make this a shrinkage rule, not a test.
        """
        variation = complexity = 0.0
        for a in range(len(self.rows[0].trials)):
            total = wins = squares = occupied = 0.0
            for row in self.rows:
                n = row.trials[a]
                if n:
                    w = row.wins[a]
                    total += n
                    wins += w
                    squares += w * w / n
                    occupied += 1
            p = wins / total if total else 0.0
            if occupied > 1 and 0 < p < 1:
                variation += max(0.0, squares - wins * p) / (p * (1.0 - p))
                complexity += occupied - 1
        return 1.0 - complexity / variation if variation > complexity else 0.0

    def predict(self, previous, ordinary, price):
        actions = range(len(ordinary))

        def rates(row):
            return tuple((row.wins[a] + 2.0 * ordinary[a]) / (row.trials[a] + 2.0) for a in actions)

        if previous is None:
            return ordinary, (0.0,) * len(ordinary), (0.0,) * len(ordinary), (0.0,) * len(ordinary)
        # Linear interpolation of the two reward endpoints. On a
        # binary payoff this uses exactly one row.
        here = self.parts(*previous)
        now = tuple(
            sum((row.wins[a] + 2.0 * ordinary[a]) / (row.trials[a] + 2.0) * mass for row, mass in here)
            for a in actions
        )
        next_value, bonus, stay = [], [], []
        for a, p in enumerate(now):
            future = self.parts(a, p)
            next_value.append(sum(max(rates(row)) * mass for row, mass in future))
            # When trying a re-entrant edge, the next visit can test
            # this very claim again. Charge its own missed trials, not
            # every time the arm was pulled elsewhere.
            extra = overlap = 0.0
            for row, mass in here:
                repeat = sum(q for target, q in future if row is target)
                overlap += mass * repeat
                extra += mass * repeat * price * sqrt(row.missed[a])
            stay.append(overlap)
            bonus.append(extra)
        return now, next_value, bonus, stay

    def learn(self, previous, a, r, retention):
        for row, mass in self.parts(*previous):
            if mass:
                row.visit(a, r, retention, mass)


class _Site:
    """Compare local histories and estimate which exits are under control."""

    def __init__(self, d, n, cues):
        self.previous = None
        self.actions = range(n)
        self.wins, self.visits = 0.5, 1.0
        self.offset = 2.0 ** (-d)
        self.exits = [{} for _ in self.actions]
        self.count = [0] * n
        self.log_odds = -log(3.0)
        self.cues = cues
        self.models = (_Returns(n, False), _Returns(n, True))
        self.prior = [0.48 if self.cues else 0.5, *[0.02 / len(self.cues) for _ in self.cues], 0.25, 0.25]
        self.weights = self.prior

    def motion(self, sites):
        if self.log_odds <= log(9.0):
            return (0.0,) * len(self.actions)
        sums = [sum(n * sites[z].wins / sites[z].visits for z, n in row.items()) for row in self.exits]
        common = sum(sums) / (sum(self.count) or 1)
        control = 1.0 / (1.0 + exp(-self.log_odds))
        return tuple(control * ((s + common) / (n + 1.0) - common) for s, n in zip(sums, self.count))

    def observe_exit(self, a, to):
        row = self.exits[a]
        split = (row.get(to, 0) + self.offset) / (self.count[a] + 1.0)
        shared = (sum(h.get(to, 0) for h in self.exits) + self.offset) / (sum(self.count) + 1.0)
        self.log_odds += log(split / shared)
        self.count[a] += 1
        row[to] = row.get(to, 0) + 1

    def predict(self, ordinary, bits, premium, alone, price):
        forecasts = [ordinary, *(cue.read(b, ordinary) for cue, b in zip(self.cues, bits, strict=True))]
        weights = self.weights.copy()
        carry = [0.0] * len(self.actions)
        bonus = list(premium)
        without_age = list(alone)
        # A dormant explanation has not earned predictive influence.
        relative = weights[0] / self.prior[0]
        for j in range(1, len(weights) - 2):
            inert = min(weights[j], relative * self.prior[j])
            weights[j] -= inert
            weights[0] += inert
        for model in self.models:
            j = len(forecasts)
            # Forecast credit alone is not evidence that a different
            # action would have changed the opportunity on return.
            earned = weights[j] > relative * self.prior[j] + 1.0e-12
            used = weights[j] * model.support() if earned else 0.0
            weights[0] += weights[j] - used
            weights[j] = used
            p, value, local, stay = model.predict(self.previous, ordinary, price)
            forecasts.append(p)
            for a, x in enumerate(value):
                carry[a] += used * x
                bonus[a] += used * (local[a] - stay[a] * premium[a])
                without_age[a] -= used * stay[a] * alone[a]
        self.forecasts = forecasts
        rates = tuple(sum(w * p[a] for w, p in zip(weights, forecasts, strict=True)) for a in self.actions)
        cue = sum(w for w, h, b in zip(weights[1:-2], self.cues, bits, strict=True) if h.active(b))
        effect = sum(weights[-2:])
        return rates, tuple(carry), (1.0 - cue - effect, cue, effect), tuple(bonus), tuple(without_age)

    def learn(self, bits, a, r, retention):
        self.weights = _revise(self.weights, self.prior, (p[a] for p in self.forecasts), r)
        for cue, b in zip(self.cues, bits, strict=True):
            cue.learn(b, a, r)
        if self.previous is not None:
            for model in self.models:
                model.learn(self.previous, a, r, retention)
        self.previous = a, r
        self.wins += r
        self.visits += 1


class RevisitAgent:
    """An uninterrupted life with binary sensors and a reward in [0,1].

    Uses the standard step/learn contract. Intended for small worlds:
    memory for histories is quadratic in both dimensions and actions;
    predicting matches by action can take cubic time in the action count.
    Price controls the square-root premium on missed opportunities.
    Retention is the fraction of inactive evidence left after one visit.
    """

    def __init__(self, n_inputs, n_actions, value_index, seed=0, *, price=0.04, retention=0.95):
        size, n, self.index = map(index, (n_inputs, n_actions, value_index))
        if not (2 <= size <= 17 and 2 <= n <= 16 and 0 <= self.index < size):
            raise ValueError("Expected 1..16 binary sensors, 2..16 actions and a valid reward index")
        if not (0 <= price <= 1 and 0 <= retention <= 1):
            raise ValueError("Invalid revisit settings")
        d = self.d = size - 1
        self.rng = Random(index(seed))
        self.views = _Views(d, n)
        self.price, self.retention = float(price), float(retention)
        self.assignments = tuple(permutations(range(n), 2))
        self.questions = tuple((i, v, j) for i in range(d) for v in (0, 1) for j in range(d) if i != j)
        self.source, self.sites, self.reports = {}, {}, {}
        self.last_decision = self.pending = None
        self.events = 0

    def _frame(self, x):
        if len(x) != self.d + 1 or not 0 <= x[self.index] <= 1:
            raise ValueError("Expected a complete observation with bounded payoff")
        bits = tuple(v for i, v in enumerate(x) if i != self.index)
        if any(v not in (0, 1) for v in bits):
            raise ValueError("Revisit needs binary sensors")
        return tuple(map(int, bits))

    def _site(self, f):
        if f not in self.sites:
            # A hypothesis about an EARLIER sensor should not fragment
            # just because the current value in its slot changes.
            cues = []
            for i, v, j in self.questions:
                key = i, v, j, f[:j] + f[j + 1 :]
                if key not in self.reports:
                    self.reports[key] = _Cue(self.assignments)
                cues.append(self.reports[key])
            self.sites[f] = _Site(self.d, len(self.views.actions), cues)
        return self.sites[f]

    def step(self, x):
        if self.pending is not None:
            raise RuntimeError("Learn the previous consequence first")
        f = self._frame(x)
        site = self._site(f)
        readings = tuple(
            self.source[i, v][j] if (i, v) in self.source else None for i, v, j in self.questions
        )
        ordinary, premium, alone = self.views.read(f, self.price)
        rates, later, votes, bonus, control = site.predict(ordinary, readings, premium, alone, self.price)
        path = site.motion(self.sites)
        ties = _ties(
            tuple(
                now + back + edge + check
                for now, back, edge, check in zip(rates, later, path, bonus, strict=True)
            )
        )
        action = self.rng.choice(ties) if len(ties) > 1 else ties[0]
        self.last_decision = RevisitDecision(
            action,
            rates,
            later,
            path,
            bonus,
            control,
            *self.views.leading(),
            votes,
        )
        self.pending = f, action, readings
        return action

    def learn(self, y):
        if self.pending is None:
            raise RuntimeError("No previous action")
        to = self._frame(y)
        r = float(y[self.index])
        f, a, bits = self.pending
        site = self.sites[f]
        site.learn(bits, a, r, self.retention)
        self.views.learn(a, r, self.retention)
        self._site(to)
        site.observe_exit(a, to)
        for i, v in enumerate(f):
            self.source[i, v] = f
        self.pending = None
        self.events += 1
