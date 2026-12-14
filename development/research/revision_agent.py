"""Did an ordinary reward change, or does it depend on how I arrived?

Offer the two-decision actor a competing explanation: the payoff here
can ignore the preceding scene, action and signal, but change over time.
Choose between predictions, not between two independently trained policies.
"""

from dataclasses import dataclass

from research.origin_agent import OriginAgent, OriginForecast


@dataclass(frozen=True, slots=True)
class Period:
    """Counts if the present regime started at one particular local visit."""

    mass: float
    tries: tuple[int, int] = (0, 0)
    wins: tuple[int, int] = (0, 0)

    def predict(self, a):
        return (self.wins[a] + 0.5) / (self.tries[a] + 1)

    def extend(self, keep, a, y):
        p = self.predict(a)
        mass = self.mass * keep * (p if y else 1 - p)
        tries = (self.tries[0] + 1 - a, self.tries[1] + a)
        wins = (self.wins[0] + (1 - a) * y, self.wins[1] + a * y)
        return Period(mass, tries, wins)


@dataclass(frozen=True, slots=True)
class Plain:
    rates: tuple[float, float] = (0.5, 0.5)
    visits: int = 0
    span: int = 0
    mass: float = 0.0

    def explain(self):
        return (
            f"action rates {tuple(round(p, 3) for p in self.rates)}, "
            f"leading history: last {self.span}/{self.visits} visits (mass {self.mass:.3f})"
        )


class Starts:
    """Where might the useful history start? Both actions share a change date.

    A new period has two independent half-win/half-loss priors, not a
    presumption that the other action got better. A surprise on one action
    can thus weaken confidence in the other, but cannot award it a win.
    """

    def __init__(self, hazard=0.005, limit=16):
        if not 0 <= hazard <= 1 or (limit is not None and (not isinstance(limit, int) or limit < 1)):
            raise ValueError("Require a probability and a positive period limit or None")
        self.hazard, self.limit = hazard, limit
        self.periods = ()
        self.view = Plain()

    def observe(self, action, won):
        h = self.hazard
        rows = [r.extend(1 - h, action, won) for r in self.periods if h < 1]
        if h or not rows:
            rows.append(Period(1.0).extend(h if rows else 1.0, action, won))
        # This is exact without pruning. A stable sort breaks equal mass
        # by existing order, not by an action number or a preferred payoff.
        rows.sort(key=lambda r: r.mass, reverse=True)
        rows = rows[: self.limit]
        z = sum(r.mass for r in rows)
        self.periods = tuple(Period(r.mass / z, r.tries, r.wins) for r in rows)
        rates = tuple((1 - h) * sum(r.mass * r.predict(a) for r in self.periods) + h * 0.5 for a in range(2))
        lead = self.periods[0]
        self.view = Plain(rates, self.view.visits + 1, sum(lead.tries), lead.mass)


@dataclass(frozen=True, slots=True)
class Prediction:
    plain: Plain
    path: OriginForecast
    share: float
    sampled_plain: bool | None

    @property
    def mean(self):
        return tuple(
            self.share * a + (1 - self.share) * b for a, b in zip(self.plain.rates * 2, self.path.mean)
        )

    @property
    def rates(self):
        if self.sampled_plain is None:
            return self.mean
        return self.plain.rates * 2 if self.sampled_plain else self.path.rates

    def explain(self):
        mode = "mean" if self.sampled_plain is None else ("plain" if self.sampled_plain else "path")
        label = f"{mode}, plain weight {self.share:.3f}; {self.plain.explain()}"
        if self.sampled_plain:
            return label
        return f"{label}; path: {self.path.explain()}"


class RevisionAgent(OriginAgent):
    """Compare two forecasts of the same reward *before* learning from it.

    A single ordinary law per current scene. Existing response memories
    still make different forecasts for different paths to the scene.
    The same mixture prices immediate outcomes and potential destinations.
    """

    memory_type = Starts

    def __init__(self, sensors, seed=0, *, renewal=0.005, **kwargs):
        if not 0 <= renewal <= 1:
            raise ValueError("renewal must be a probability")
        super().__init__(sensors, seed, pairs=sensors >= 2, **kwargs)
        self.renewal = renewal
        self.ordinary = {}
        self.share = {}

    def _forecast(self, x, predecessor, rng=None, *, source=None):
        plain = self.ordinary[x].view if x in self.ordinary else Plain()
        weight = self.share.get(x, 0.5)
        path = super()._forecast(x, predecessor, rng, source=source)
        draw = None if rng is None else rng.random() < weight
        return Prediction(plain, path, weight, draw)

    def _outcome(self, origin, predecessor, signal, action, won):
        if origin not in self.ordinary:
            self.ordinary[origin] = self.memory_type(self.renewal)
        ordinary = self.ordinary[origin]
        p = ordinary.view.rates[action]
        w = self.share.get(origin, 0.5)
        # This is the path likelihood BEFORE counting this observation.
        q = super()._outcome(origin, predecessor, signal, action, won)
        a = w * (p if won else 1 - p)
        posterior = a / (a + (1 - w) * q)
        # Keep a way back if precedence becomes useful or ceases to be.
        self.share[origin] = (1 - self.hazard) * posterior + self.hazard * 0.5
        ordinary.observe(action, won)
