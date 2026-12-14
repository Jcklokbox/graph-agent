"""What would testing a disappointing action teach on the next visit?

Only the ordinary-rate explanation earns this credit. On that explanation
update the tested rate, not its rival. Treat the response available at the
next step as fixed. Evaluate a possible win AND a possible loss before the
real action; neither possibility is ever recorded as experience.
"""

from dataclasses import dataclass
from math import cos, pi

from research.event_agent import EventAgent
from research.response_agent import ResponseOffer
from research.revision_agent import Plain

# A small symmetric prior with more resolution near zero and one.
GRID = tuple((1 - cos(pi * (i + 0.5) / 8)) / 2 for i in range(8))
PRIOR = (1 / len(GRID),) * len(GRID)


def mean(weights):
    return sum(w * p for w, p in zip(weights, GRID))


class Snapshot(Plain):
    __slots__ = ()

    def explain(self):
        return f"independent rates {tuple(round(p, 3) for p in self.rates)}, {self.visits} visits"


class Drift:
    """Each action's rate can change without warning on a local visit."""

    def __init__(self, renewal):
        if not 0 <= renewal <= 1:
            raise ValueError("Renewal must be a probability")
        self.renewal = renewal
        self.mass = (PRIOR, PRIOR)
        self.view = Snapshot()

    def observe(self, action, won):
        rows = list(self.mass)
        chosen = [w * (p if won else 1 - p) for w, p in zip(rows[action], GRID)]
        z = sum(chosen)
        rows[action] = [w / z for w in chosen]
        # An action not taken can become uncertain; it did NOT receive a reward.
        h = self.renewal
        self.mass = tuple(tuple((1 - h) * w + h * prior for w, prior in zip(row, PRIOR)) for row in rows)
        self.view = Snapshot(tuple(map(mean, self.mass)), self.view.visits + 1)


@dataclass(frozen=True, slots=True)
class Trial:
    before: float
    after_loss: float
    after_win: float
    gain: float


def response(option):
    """Fixed reply model. Total value at current win rate p is b + m*p."""
    if not option.replies:
        return 0.5, 1.0
    loss = win = 0.0
    for r in option.replies:
        rates = r.forecast.mean
        loss += r.probability * max(rates[:2])
        win += r.probability * max(rates[2:])
    return loss, 1 + win - loss


def consider(weights, line, rival):
    """Value on one return if we learned this action's outcome now.

    For a Bernoulli rate with mean p and variance v the next mean
    after a win is p + v/p and after a loss p - v/(1-p).
    GRID is strictly inside (0, 1), including after many failures.
    """
    p = mean(weights)
    v = sum(w * (rate - p) ** 2 for w, rate in zip(weights, GRID))
    b, m = line
    before = b + m * p
    loss, win = before - m * v / (1 - p), before + m * v / p
    # Gain is zero when neither outcome could change the decision.
    if before >= rival:
        gain = (1 - p) * max(0.0, rival - loss)
    else:
        gain = p * max(0.0, win - rival)
    return Trial(before, loss, win, gain)


@dataclass(frozen=True, slots=True)
class ReturnOffer(ResponseOffer):
    trials: tuple[Trial, Trial]
    returns: float | tuple[float, float]

    @property
    def credit(self):
        ordinary = self.current.weights[1]
        counts = self.returns if isinstance(self.returns, tuple) else (self.returns,) * 2
        return tuple(n * ordinary * t.gain for n, t in zip(counts, self.trials))

    @property
    def base(self):
        return super(ReturnOffer, self).scores

    @property
    def scores(self):
        return tuple(score + credit for score, credit in zip(self.base, self.credit))

    @property
    def mean_scores(self):
        raw = super(ReturnOffer, self).mean_scores
        return tuple(score + credit for score, credit in zip(raw, self.credit))

    def explain(self, action):
        counts = self.returns
        estimate = ", ".join(f"{n:.2f}" for n in counts) if isinstance(counts, tuple) else f"{counts:.2f}"
        lines = [
            super(ReturnOffer, self).explain(action),
            f"Expected repeats {estimate}; ordinary weight {self.current.weights[1]:.3f}",
        ]
        for a, t in enumerate(self.trials):
            lines.append(
                f"  {a}: ordinary total {t.before:.4f}, if tried then loss/win "
                f"{t.after_loss:.4f}/{t.after_win:.4f}; gain per return {t.gain:.4f}, "
                f"credit {self.credit[a]:.4f}"
            )
        return "\n".join(lines)


class ReturnAgent(EventAgent):
    """Price a trial by how often this scene has actually come back.

    An exponentially weighted count of past occurrences approximates
    useful future repetitions, assuming similar local traffic. This is
    not a provided time limit or a schedule of required checks.
    """

    memory_type = Drift

    def __init__(self, sensors, seed=0, *, renewal=0.02, retention=0.98, **kwargs):
        if not 0 <= retention < 1:
            raise ValueError("Retention must be in [0, 1)")
        super().__init__(sensors, seed, share=True, renewal=renewal, **kwargs)
        self.retention = retention
        self.traffic = {}

    def repeats(self, x):
        stamp, count = self.traffic.get(x, (0, 0.0))
        return count * self.retention ** (self.motion.events - stamp)

    def useful_repeats(self, origin, forecast):
        return self.repeats(origin)

    def offer(self, origin, rng=None):
        d = super().offer(origin, rng)
        model = self.places.get(origin, self.empty).ordinary
        lines = tuple(map(response, d.options))
        totals = tuple(b + m * p for (b, m), p in zip(lines, d.current.plain.rates))
        mass = model.mass
        trials = tuple(consider(mass[a], lines[a], totals[1 - a]) for a in range(2))
        return ReturnOffer(
            d.origin,
            d.previous,
            d.options,
            d.sampled,
            d.anticipates,
            d.current,
            d.anchored,
            trials,
            self.useful_repeats(origin, d.current),
        )

    def _record(self, origin, action, won, destination):
        count = self.retention * (1 + self.repeats(origin))
        super()._record(origin, action, won, destination)
        self.traffic[origin] = self.motion.events, count
