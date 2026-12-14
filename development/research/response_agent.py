"""What else could work on a path we stopped taking?

A replacement reward model for the two-choice research actor. The same
predictor prices the current response and the possible next responses.
Only the latter can be sampled. A local clock can widen uncertainty,
never supply a reward for an untried path.
"""

from collections import Counter
from dataclasses import dataclass
from itertools import product
from random import Random
from typing import Protocol

from research.signal_agent import BinaryLoop, Law, MotionEvidence, Option, Reply, SignalOffer, Table, values

# Every binary function of (preceding reward, chosen action), in that order.
# Two fidelities: exact or halfway between exact and chance. Index 0 is
# instead a learned independent rate for each action. No preferred function.
MAPS = tuple(product((0.0, 1.0), repeat=4)) + tuple(product((0.25, 0.75), repeat=4))
PRIOR = (0.5,) + (0.5 / len(MAPS),) * len(MAPS)
COLUMNS = tuple(zip(*MAPS))
LIKELIHOOD = tuple((tuple(1 - p for p in col), col) for col in COLUMNS)


@dataclass(frozen=True, slots=True)
class Forecast:
    visits: int
    gap: int
    renewal: float
    plain: float
    mean: tuple[float, ...]
    selected: int | None
    probability: float
    _plain_rates: tuple[float, ...]

    @property
    def rates(self):
        if self.selected is None:
            return self.mean
        if self.selected == 0:
            return self._plain_rates
        return MAPS[self.selected - 1]

    def explain(self):
        mode = (
            "mean" if self.selected is None else ("rates" if self.selected == 0 else f"map {self.selected}")
        )
        return (
            f"{self.visits} observations, gap {self.gap}, renewal {self.renewal:.3f}, "
            f"plain weight {self.plain:.3f}, {mode} (mass {self.probability:.3f})"
        )


class Responses:
    """One destination and one preceding action. Condition on its result or not.

    The plain expert learns even when another expert predicts better. Its
    counts are never erased by renewal. We track uncertainty about *which
    predictor to use*, not a posterior over resets of the whole learner.
    """

    def __init__(self, actions=None):
        self.last = self.count = 0
        self.actions = (Table(), Table()) if actions is None else actions
        self.weights = PRIOR
        # Unconditional contribution to each win probability from fixed maps.
        self.fixed = (0.25,) * 4

    def _clock(self, visit, hazard, dormant):
        if not self.last:
            return 0, 0.0
        gap = visit - self.last if dormant else 1
        return gap, 1 - (1 - hazard) ** gap

    def forecast(self, visit, hazard, dormant, rng=None):
        gap, new = self._clock(visit, hazard, dormant)
        keep = 1 - new
        plain = keep * self.weights[0] + new * PRIOR[0]
        rates = (self.actions[0].mean(), self.actions[1].mean()) * 2
        means = tuple(plain * p + keep * q + new * 0.25 for p, q in zip(rates, self.fixed))
        selected, mass = None, 1.0
        if rng is not None:
            # One draw for both possible outcomes and both future choices.
            u = rng.random()
            for selected, (w, prior) in enumerate(zip(self.weights, PRIOR)):
                mass = keep * w + new * prior
                u -= mass
                if u < 0:
                    break
        return Forecast(self.count, gap, new, plain, means, selected, mass, rates)

    def observe(self, visit, hazard, dormant, signal, action, won):
        _, new = self._clock(visit, hazard, dormant)
        if signal is not None:
            # All predictions use the old counts. An unseen signal on the
            # first step is not an observation of zero.
            p = self.actions[action].mean()
            base = ((1 - new) * self.weights[0] + new * PRIOR[0]) * (p if won else 1 - p)
            likelihood = LIKELIHOOD[2 * signal + action][won]
            retained = 1 - new
            injection = new * PRIOR[1]
            fixed = [(retained * w + injection) * q for w, q in zip(self.weights[1:], likelihood)]
            # Keep the noisy expert representable even after a very long
            # deterministic history with zero hazard.
            base = max(base, 1e-250)
            z = base + sum(fixed)
            posterior = tuple(w / z for w in fixed)
            self.weights = (base / z, *posterior)
            self.fixed = tuple(sum(w * p for w, p in zip(posterior, col)) for col in COLUMNS)
        self.actions[action].observe(won)
        self.count += 1
        self.last = visit
        # The normalizer was the predictive probability of the real outcome.
        # There is no preceding signal for the initial transition.
        return z if signal is not None else 0.5


def anchor_response(p, mean, draw):
    """Sample the effect of knowing, not the payoff of a fixed response.

    For each future action separately, preserve its mean when the current
    answer is not yet known. Limit the sampled contrast so both conditional
    probabilities are feasible. This is a decision restriction, not a new
    likelihood, and is never used to update the model.
    """
    loss, win = [], []
    for b in range(2):
        m = (1 - p) * mean[b] + p * mean[b + 2]
        if 0 < p < 1:
            upper = min(m / p, (1 - m) / (1 - p))
            lower = max((m - 1) / p, -m / (1 - p))
            contrast = min(upper, max(lower, draw[b + 2] - draw[b]))
        else:
            contrast = 0.0
        loss.append(min(1.0, max(0.0, m - p * contrast)))
        win.append(min(1.0, max(0.0, m + (1 - p) * contrast)))
    return tuple(loss), tuple(win)


class ResponseView(Protocol):
    mean: tuple[float, ...]

    @property
    def rates(self) -> tuple[float, ...]: ...

    def explain(self) -> str: ...


@dataclass(frozen=True, slots=True)
class Scenario(Reply):
    forecast: ResponseView


@dataclass(frozen=True, slots=True)
class ResponseOffer(SignalOffer):
    current: ResponseView
    anchored: bool

    @property
    def mean_scores(self):
        """What if we had kept the same memory but used no hypothetical map?"""
        scores = []
        for o in self.options:
            future = 0.0 if o.replies else 0.5
            for reply in o.replies:
                rates = reply.forecast.mean
                future += reply.probability * values(o.now, rates[:2], rates[2:])[1]
            scores.append(o.now + future)
        return tuple(scores)

    def explain(self, action):
        lines = [SignalOffer.explain(self, action), "  Current: " + self.current.explain()]
        if self.anchored:
            lines.append("  Fixed-response payoffs held at their means; only answer contrasts sampled.")
        for a, option in enumerate(self.options):
            for reply in option.replies:
                lines.append(f"  If {a} reaches {reply.destination}: {reply.forecast.explain()}")
        lines.append(f"  Without a sampled response: {tuple(round(v, 4) for v in self.mean_scores)}")
        return "\n".join(lines)


class ResponseAgent(BinaryLoop):
    """Use mean payoffs now; consider a possible response rule at the next place.

    hazard: assumed probability of redrawing the active predictor on each
    return to its place. With dormant=False, count only the next actual
    visit through this preceding action. With sample=False take means only.
    With anchor=True vary only the contrast between the possible answers.
    """

    memory = Responses

    def __init__(self, sensors, seed=0, *, hazard=0.005, dormant=True, sample=True, anchor=False):
        if not 0 <= hazard <= 1:
            raise ValueError("hazard must be a probability")
        self.sensors, self.rng = sensors, Random(seed)
        self.hazard, self.dormant, self.sample = hazard, dormant, sample
        self.anchor = anchor
        self.motion = MotionEvidence(sensors, revise=True)
        self.visits = Counter()
        self.laws = {}
        self.previous = self.pending = self.last_decision = self.source = None

    def _new(self, x, predecessor, *, record):
        return self.memory()

    def _forecast(self, x, predecessor, rng=None, *, source=None):
        law = self.laws.get((x, predecessor))
        if law is None:
            law = self._new(x, predecessor, record=False)
        return law.forecast(self.visits[x] + 1, self.hazard, self.dormant, rng)

    def _option(self, origin, a, now, rng):
        arrivals = self.motion.shared.get(origin)
        if not arrivals:
            return Option(now, 0.5, 0.5)
        masses = self.motion.masses(origin, a)
        n = arrivals.total()
        replies = []
        committed = adaptive = 0.0
        for y, visits in arrivals.items():
            f = self._forecast(y, a, rng, source=origin)
            if self.anchor and rng is not None:
                loss, win = anchor_response(now, f.mean, f.rates)
            else:
                loss, win = f.rates[:2], f.rates[2:]
            p = masses[y] / n
            replies.append(Scenario(y, visits, p, loss, win, f))
            before, after = values(now, loss, win)
            committed += p * before
            adaptive += p * after
        return Option(now, committed, adaptive, tuple(replies))

    def offer(self, origin, rng=None):
        predecessor, signal = self.previous or (None, None)
        current = self._forecast(origin, predecessor, source=self.source)
        now = current.mean[2 * signal : 2 * signal + 2] if signal is not None else (0.5, 0.5)
        options = tuple(self._option(origin, a, now[a], rng) for a in range(2))
        return ResponseOffer(
            origin, self.previous, options, False, True, current, self.anchor and rng is not None
        )

    def _record(self, origin, action, won, destination):
        predecessor, signal = self.previous or (None, None)
        self.visits[origin] += 1
        self._outcome(origin, predecessor, signal, action, won)
        self.motion.learn(origin, action, destination)
        self.source = origin
        self.previous = action, won

    def _outcome(self, origin, predecessor, signal, action, won):
        key = origin, predecessor
        if key not in self.laws:
            self.laws[key] = self._new(origin, predecessor, record=True)
        self.laws[key].observe(self.visits[origin], self.hazard, self.dormant, signal, action, won)


@dataclass(slots=True)
class OrdinaryRate:
    """An empirical rate can share evidence across predecessors or separate them."""

    law: Law
    predecessor: int | None

    def mean(self):
        return self.law.predict(self.predecessor)

    def observe(self, won):
        self.law.learn(self.predecessor, won)


class SharedResponseAgent(ResponseAgent):
    """Only share the ordinary predictor. Keep response maps path-specific.

    Compare one rate per current action against separate rates according
    to the preceding action. The existing Law scores these predictions
    online before counting each realized reward.
    """

    def __init__(self, sensors, seed=0, **kwargs):
        super().__init__(sensors, seed, **kwargs)
        self.rates = {}

    def _new(self, x, predecessor, *, record):
        if x not in self.rates:
            if not record:
                return Responses()
            self.rates[x] = Law(), Law()
        return Responses(tuple(OrdinaryRate(law, predecessor) for law in self.rates[x]))
