"""Did something one step back change what can be done at this arrival?

Not a second actor voting on the action. Replace the predictive memory
inside ResponseAgent; keep its acting scores, motion and observation loop.
"""

from dataclasses import dataclass
from itertools import combinations
from math import exp, log

from research.response_agent import ResponseAgent, Responses, ResponseView


@dataclass(frozen=True, slots=True)
class OriginForecast:
    source: tuple[int, ...] | None
    basis: tuple[str, ...]
    weights: tuple[float, ...]
    mean: tuple[float, ...]
    selected: int | None
    sample: ResponseView | None

    @property
    def rates(self):
        return self.sample.rates if self.sample is not None else self.mean

    def explain(self):
        odds = ", ".join(f"{key}={p:.3f}" for key, p in zip(self.basis, self.weights))
        result = f"from {self.source}: {odds}"
        if self.sample is not None:
            result += f"; drew {self.basis[self.selected]}: {self.sample.explain()}"
        return result


class Origins:
    """Compare pooling with asking about anonymous bits of the departure frame.

    Each candidate predicts the very same chosen payoffs before learning
    them. A candidate's unvisited branch has no outcome counts. The exact
    control splits by the whole frame without borrowing between frames.
    """

    memory = Responses

    def __init__(self, sensors, exact=False, pairs=False):
        if sensors < 1 or (pairs and (sensors < 2 or exact)):
            raise ValueError("Pairs require at least two bits and non-exact memory")
        self.pairs = tuple(combinations(range(sensors), 2)) if pairs else ()
        self.exact = exact
        self.basis = ("frame",) if exact else ("pool",) + tuple(f"bit {i}" for i in range(sensors))
        prior = (1.0,) if exact else (0.5,) + (0.5 / sensors,) * sensors
        if pairs:
            # Do not let the quadratic number of pairs buy them a larger prior.
            self.basis += tuple(f"bits {i},{j}" for i, j in self.pairs)
            prior = (0.5,) + (0.25 / sensors,) * sensors + (0.25 / len(self.pairs),) * len(self.pairs)
        self.log_weights = tuple(map(log, prior))
        self.weights = prior
        self.paths = {}

    def _keys(self, source):
        if self.exact:
            return (source,)
        if source is None:
            # Only the very first action has no origin. No fabricated zero bit.
            return (None,) * len(self.basis)
        return (None, *source) + tuple((source[i], source[j]) for i, j in self.pairs)

    def forecast(self, source, visit, hazard, dormant, rng=None):
        selected = chosen = None
        if rng is not None:
            u = rng.random()
            for selected, w in enumerate(self.weights):
                u -= w
                if u < 0:
                    break
        mean = [0.0] * 4
        for i, key in enumerate(self._keys(source)):
            model = self.paths.get((i, key))
            if model is None:
                model = self.memory()
            view = model.forecast(visit, hazard, dormant, rng if i == selected else None)
            if i == selected:
                chosen = view
            for b, p in enumerate(view.mean):
                mean[b] += self.weights[i] * p
        return OriginForecast(source, self.basis, self.weights, tuple(mean), selected, chosen)

    def observe(self, source, visit, hazard, dormant, signal, action, won):
        evidence = 0.0
        log_weights = []
        for i, key in enumerate(self._keys(source)):
            if (i, key) not in self.paths:
                self.paths[i, key] = self.memory()
            model = self.paths[i, key]
            likelihood = model.observe(visit, hazard, dormant, signal, action, won)
            evidence += self.weights[i] * likelihood
            log_weights.append(self.log_weights[i] + log(likelihood))
        top = max(log_weights)
        self.log_weights = tuple(w - top for w in log_weights)
        masses = tuple(map(exp, self.log_weights))
        total = sum(masses)
        self.weights = tuple(m / total for m in masses)
        return evidence  # weighted by the predictions before this outcome


class OriginAgent(ResponseAgent):
    """Offer the same planner a posterior over which previous sensor to retain."""

    prior = Origins

    def __init__(self, sensors, seed=0, *, exact=False, pairs=False, **kwargs):
        self.prior(sensors, exact, pairs)  # validate before the first action
        self.pairs = pairs
        super().__init__(sensors, seed, **kwargs)
        self.exact = exact

    def _forecast(self, x, predecessor, rng=None, *, source=None):
        law = self.laws.get((x, predecessor))
        if law is None:
            law = self.prior(self.sensors, self.exact, self.pairs)
        return law.forecast(source, self.visits[x] + 1, self.hazard, self.dormant, rng)

    def _outcome(self, origin, predecessor, signal, action, won):
        key = origin, predecessor
        if key not in self.laws:
            self.laws[key] = self.prior(self.sensors, self.exact, self.pairs)
        return self.laws[key].observe(
            self.source, self.visits[origin], self.hazard, self.dormant, signal, action, won
        )
