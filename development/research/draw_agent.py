"""An alternative to pricing a trial: sample the immediate rate instead.

A research control with the same event, motion and rate memories as
SeasonAgent. This changes acting, never the received observations.
"""

from dataclasses import dataclass

from research.response_agent import ResponseOffer
from research.return_agent import GRID
from research.season_agent import SeasonAgent


@dataclass(frozen=True, slots=True)
class DrawOffer(ResponseOffer):
    source: str

    def explain(self, action):
        return super(DrawOffer, self).explain(action) + f"\nImmediate estimate: {self.source}"


def draw_rates(model, forecast, now, rng):
    # The ordinary predictor and all the other predictors partition
    # the current mean. Retain one common source for the two actions.
    ordinary = forecast.weights[1]
    if rng.random() < ordinary:
        return tuple(rng.choices(GRID, weights=row)[0] for row in model.mass), "draw from ordinary rates"
    rest = tuple((p - ordinary * m) / (1 - ordinary) for p, m in zip(now, forecast.plain.rates))
    return rest, "conditional mean of non-ordinary rates"


class DrawNow(SeasonAgent):
    """No trial credit. Draw from the same beliefs, not a pure bandit."""

    def offer(self, origin, rng=None):
        predecessor, signal = self.previous or (None, None)
        current = self._forecast(origin, predecessor, source=self.source)
        now = current.mean[2 * signal : 2 * signal + 2] if signal is not None else (0.5, 0.5)
        source = "mean"
        if rng is not None and signal is not None:
            model = self.places.get(origin, self.empty).ordinary
            now, source = draw_rates(model, current, now, rng)
        options = tuple(self._option(origin, a, now[a], rng) for a in range(2))
        return DrawOffer(
            origin,
            self.previous,
            options,
            source != "mean",
            True,
            current,
            self.anchor and rng is not None,
            source,
        )
