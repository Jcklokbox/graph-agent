"""Binary research actor. Which forgotten opportunity does a check actually test?

Two physically different visits can be evidence for one decision. Two
similar-looking visits may require different answers. Compare forecasts
on paid outcomes before changing any row; no model gets a second action.
"""

from dataclasses import dataclass
from itertools import combinations
from math import comb, exp, log, sqrt
from random import Random


@dataclass(frozen=True, slots=True)
class Decision:
    frame: tuple[int, ...]
    action: int
    now: tuple[float, float]
    revisit: tuple[float, float]
    on_return: float
    via_motion: float
    leading_projection: tuple[int, ...]
    projection_weight: float
    leading_missed: tuple[int, int]
    ordinary: float
    recall: float
    carry: float

    @property
    def before_revisit(self):
        return self.now[1] - self.now[0] + self.on_return + self.via_motion

    @property
    def margin(self):
        return self.before_revisit + self.revisit[1] - self.revisit[0]

    @property
    def recheck(self):
        """Would the strict ranking here reverse without the age premium?"""
        return (
            self.before_revisit * self.margin < 0 and min(abs(self.margin), abs(self.before_revisit)) > 1e-12
        )

    def explain(self):
        return (
            f"Frame {self.frame}, choose {self.action}. Forecast {self.now[0]:.3f} vs {self.now[1]:.3f}. "
            f"Action 1 minus 0: on return {self.on_return:+.3f}, via motion {self.via_motion:+.3f}, "
            f"for rechecking {self.revisit[1] - self.revisit[0]:+.3f}; margin {self.margin:+.3f}. "
            f"Leading sensor subset {self.leading_projection} ({self.projection_weight:.1%}), missed opportunities {self.leading_missed}. "
            f"Vote: ordinary {self.ordinary:.1%}, earlier cue {self.recall:.1%}, "
            f"previous choice here {self.carry:.1%}."
        )


def update(weights, prior, likelihoods):
    """Fixed share: a previously poor explanation can return after a real change."""
    masses = [w * u for w, u in zip(weights, likelihoods, strict=True)]
    total = sum(masses)
    return [0.995 * m / total + 0.005 * p for m, p in zip(masses, prior, strict=True)]


class Row:
    """One local choice. Only a seen reward increases the evidence."""

    __slots__ = ("count", "missed", "wins")

    def __init__(self):
        self.wins, self.count, self.missed = [0.0, 0.0], [0.0, 0.0], [0, 0]

    def rate(self, a):
        return (self.wins[a] + 0.5) / (self.count[a] + 1)

    def observe(self, a, r):
        self.wins[a] += r
        self.count[a] += 1

    def visit(self, a, r, retention):
        # Keep a longer usable history for continuously sampled opportunities.
        # Neglect moves a claim towards .5, not towards a fictional success.
        b = 1 - a
        keep = min(1.0, 32 / (self.count[a] + 1))
        self.wins[a] *= keep
        self.count[a] *= keep
        self.observe(a, r)
        self.wins[b] *= retention
        self.count[b] *= retention
        self.missed[b] += 1
        self.missed[a] = 0


class Views:
    """Each projection has its own visit clock. Unrelated visits need not age a row."""

    def __init__(self, sensors, pooling):
        sizes = sorted({0, 1, min(2, sensors), sensors}) if pooling else [sensors]
        self.keys = [s for k in sizes for s in combinations(range(sensors), k)]
        self.prior = [1 / (len(sizes) * comb(sensors, len(s))) for s in self.keys]
        self.weights = self.prior
        self.tables = [{} for _ in self.keys]

    def read(self, frame, price):
        rows = []
        for subset, table in zip(self.keys, self.tables):
            key = tuple(frame[i] for i in subset)
            if key not in table:
                table[key] = Row()
            rows.append(table[key])
        self.rows = rows
        p = tuple(sum(w * row.rate(a) for w, row in zip(self.weights, rows)) for a in range(2))
        bonus = tuple(
            sum(w * (price * sqrt(row.missed[a])) for w, row in zip(self.weights, rows)) for a in range(2)
        )
        return p, bonus

    def learn(self, a, r, retention):
        probs = [row.rate(a) for row in self.rows]
        self.weights = update(self.weights, self.prior, (p if r else 1 - p for p in probs))
        for row in self.rows:
            row.visit(a, r, retention)


class Cue:
    """A competing, fallible hypothesis: a recalled bit predicts the direction of choice.

    The hidden direction can reverse (.01); its indicated choice may fail
    (.25). Score this constrained model against ordinary, asymmetric rates.
    A constant register is not evidence that recalling a difference helps.
    """

    __slots__ = ("positive", "seen")

    def __init__(self):
        self.seen, self.positive = 0, 0.5

    def varies(self, bit):
        return bit is not None and (self.seen | (1 << bit)) == 3

    def read(self, bit, ordinary):
        if not self.varies(bit):
            return ordinary
        q = 0.25 + 0.5 * self.positive
        return (q, 1 - q) if bit else (1 - q, q)

    def learn(self, bit, a, r):
        if bit is None:
            return
        self.seen |= 1 << bit
        likelihood = 0.75 if (a ^ bit) == r else 0.25
        u = self.positive * likelihood
        v = (1 - self.positive) * (1 - likelihood)
        self.positive = 0.01 + 0.98 * u / (u + v)


class Return:
    """Can the choice (or choice and outcome) here affect the next visit?"""

    def __init__(self, outcome):
        self.outcome = outcome
        self.rows = [Row() for _ in range(4 if outcome else 2)]

    def row(self, a, r):
        return self.rows[2 * a + r if self.outcome else a]

    def read(self, previous, ordinary, plan):
        # Unseen histories are not new arms with .5 forecasts. Reuse
        # the ordinary prediction, with the weight of two observations.
        def rate(row, arm):
            return (row.wins[arm] + 2 * ordinary[arm]) / (row.count[arm] + 2)

        def value(a, r):
            row = self.row(a, r)
            return max(rate(row, 0), rate(row, 1))

        if previous is None:
            return ordinary, 0.0
        row = self.row(*previous)
        rates = rate(row, 0), rate(row, 1)
        if not plan:
            return rates, 0.0
        values = [(1 - p) * value(a, 0) + p * value(a, 1) for a, p in enumerate(rates)]
        return rates, values[1] - values[0]


class Edges:
    """Only credit destination values in proportion to evidence of control over motion."""

    def __init__(self, sensors):
        self.offset = 2.0 ** (-sensors)
        self.exits, self.totals = [{}, {}], [0, 0]
        self.log_odds = -log(3.0)

    def observe(self, a, destination):
        hits = self.exits[a]
        split = (hits.get(destination, 0) + self.offset) / (self.totals[a] + 1)
        shared = (sum(row.get(destination, 0) for row in self.exits) + self.offset) / (sum(self.totals) + 1)
        self.log_odds += log(split / shared)
        hits[destination] = hits.get(destination, 0) + 1
        self.totals[a] += 1

    def delta(self, places):
        sums = [sum(n * places[z].value() for z, n in rows.items()) for rows in self.exits]
        common = sum(sums) / (sum(self.totals) or 1)
        left, right = ((s + common) / (n + 1) for s, n in zip(sums, self.totals))
        tail = exp(-abs(self.log_odds))
        weight = (1 if self.log_odds >= 0 else tail) / (1 + tail)
        return weight * (right - left)


class Site:
    """Evidence about competing histories is local: unrelated jobs do not vote."""

    def __init__(self, sensors, questions, effects):
        self.previous = None
        self.edges = Edges(sensors)
        self.wins, self.count = 0.5, 1.0
        self.cues = [Cue() for _ in questions]
        self.returns = [Return(False), Return(True)] if effects else []
        recall_mass = 0.02 if self.cues else 0.0
        carry_mass = 0.5 if self.returns else 0.0
        self.prior = [1.0 - recall_mass - carry_mass]
        for group, mass in ((self.cues, recall_mass), (self.returns, carry_mass)):
            if group:
                self.prior.extend([mass / len(group)] * len(group))
        self.weights = self.prior

    def value(self):
        return self.wins / self.count

    def offer(self, ordinary, bits, plan):
        forecasts = [ordinary, *(c.read(b, ordinary) for c, b in zip(self.cues, bits, strict=True))]
        later = 0.0
        # A history may agree with the ordinary row without having
        # earned credit for a future consequence. Spend only the mass
        # above unchanged prior odds against the ordinary forecast.
        weights = self.weights.copy()
        for model in self.returns:
            j = len(forecasts)
            rest = min(weights[j], self.weights[0] * self.prior[j] / self.prior[0])
            weights[j] -= rest
            weights[0] += rest
            rates, delta = model.read(self.previous, ordinary, plan)
            later += weights[j] * delta
            forecasts.append(rates)
        self.forecasts = forecasts
        now = tuple(sum(w * row[a] for w, row in zip(weights, forecasts, strict=True)) for a in range(2))
        return now, later, weights

    def learn(self, bits, a, r, retention):
        self.weights = update(
            self.weights, self.prior, (row[a] if r else 1 - row[a] for row in self.forecasts)
        )
        for cue, bit in zip(self.cues, bits, strict=True):
            cue.learn(bit, a, r)
        if self.previous is not None:
            for model in self.returns:
                model.row(*self.previous).visit(a, r, retention)
        self.previous = a, r
        self.wins += r
        self.count += 1


class RevisitAgent:
    """One actor per uninterrupted life. No episode marker, policy name or clock input."""

    def __init__(
        self,
        sensors,
        seed=0,
        *,
        price=0.04,
        retention=0.95,
        pooling=True,
        recall=True,
        effects=True,
        plan=True,
        paths=True,
        renew_history=True,
    ):
        if not isinstance(sensors, int) or not 1 <= sensors <= 32:
            raise ValueError("Expected 1..32 binary sensors")
        if not 0 <= price <= 1 or not 0 <= retention <= 1:
            raise ValueError("Invalid revisit settings")
        self.sensors, self.rng = sensors, Random(seed)
        self.price, self.retention, self.plan, self.paths = price, retention, plan, paths
        self.effects = effects
        self.history_retention = retention if renew_history else 1.0
        self.views = Views(sensors, pooling)
        self.questions = (
            [(i, v, j) for i in range(sensors) for v in (0, 1) for j in range(sensors) if j != i]
            if recall
            else []
        )
        self.last_seen, self.places = {}, {}
        self.events = 0
        self.pending = self.last_decision = None

    def _frame(self, x):
        if len(x) != self.sensors + 1 or any(v not in (0, 1) for v in x[:-1]):
            raise ValueError("Expected binary sensors before a final reward")
        return tuple(map(int, x[:-1]))

    def _site(self, frame):
        if frame not in self.places:
            self.places[frame] = Site(self.sensors, self.questions, self.effects)
        return self.places[frame]

    def step(self, x):
        if self.pending is not None:
            raise RuntimeError("Learn the previous consequence first")
        f = self._frame(x)
        site = self._site(f)
        ordinary, bonus = self.views.read(f, self.price)
        readings = [
            self.last_seen[i, v][j] if (i, v) in self.last_seen else None for i, v, j in self.questions
        ]
        rates, later, weights = site.offer(ordinary, readings, self.plan)
        path = site.edges.delta(self.places) if self.paths else 0.0
        delta = rates[1] - rates[0] + later + path + bonus[1] - bonus[0]
        a = self.rng.randrange(2) if abs(delta) <= 1e-12 else int(delta > 0)
        leader = self.views.weights.index(max(self.views.weights))
        boundary = 1 + len(site.cues)
        # A constant cue falls back to the ordinary forecast; report
        # only votes that actually invoke an earlier observation.
        cue_vote = sum(
            w for w, c, b in zip(weights[1:boundary], site.cues, readings, strict=True) if c.varies(b)
        )
        carry_vote = sum(weights[boundary:])
        self.last_decision = Decision(
            f,
            a,
            rates,
            bonus,
            later,
            path,
            self.views.keys[leader],
            self.views.weights[leader],
            tuple(self.views.rows[leader].missed),
            1.0 - cue_vote - carry_vote,
            cue_vote,
            carry_vote,
        )
        self.pending = f, a, readings
        return a

    def learn(self, y):
        if self.pending is None:
            raise RuntimeError("No previous action")
        destination = self._frame(y)
        if y[-1] not in (0, 1):
            raise ValueError("Expected binary reward")
        f, a, readings = self.pending
        r = int(y[-1])
        site = self.places[f]
        site.learn(readings, a, r, self.history_retention)
        self.views.learn(a, r, self.retention)
        if self.paths:
            self._site(destination)
            site.edges.observe(a, destination)
        for i, v in enumerate(f):
            self.last_seen[i, v] = f
        self.pending = None
        self.events += 1
