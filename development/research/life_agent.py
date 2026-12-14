"""What makes old evidence stale: visits here, or time spent elsewhere?

A clock is a hypothesis about the persistence of an ordinary reward
rate. The clocks predict a *single* real observation. They share its
likelihood, not fabricated rewards or separate decisions.
"""

from dataclasses import dataclass

from research.return_agent import GRID, PRIOR, mean
from research.revision_agent import Plain
from research.season_agent import SeasonAgent


@dataclass(frozen=True, slots=True)
class Clock:
    visits: bool
    renewal: float

    def __post_init__(self):
        if not 0 <= self.renewal <= 1:
            raise ValueError("Renewal must be a probability")

    def survival(self, gap):
        if gap == 0:
            return 1.0
        return (1 - self.renewal) ** (1 if self.visits else gap)


def clocks(renewal):
    if not 0 <= renewal <= 1:
        raise ValueError("Renewal must be a probability")
    levels = (renewal / 5, renewal, min(5 * renewal, 1.0))
    return tuple(Clock(v, h) for v in (False, True) for h in levels)


def age(row, keep):
    return tuple(keep * w + (1 - keep) * prior for w, prior in zip(row, PRIOR))


class Record:
    """Posterior conditional on one clock, just after the last outcome."""

    def __init__(self):
        self.rows = [PRIOR, PRIOR]
        self.rates = (0.5, 0.5)
        self.count = 0.0

    def observe(self, keep, action, won):
        # A long absence can widen uncertainty about BOTH actions.
        # Only the chosen action supplies a likelihood and an update.
        self.rows = [age(row, keep) for row in self.rows]
        likelihoods = [w * (p if won else 1 - p) for p, w in zip(GRID, self.rows[action])]
        p = sum(likelihoods)
        self.rows[action] = tuple(x / p for x in likelihoods)
        self.rates = tuple(map(mean, self.rows))
        self.count = 1 + self.count * keep
        return p


@dataclass(frozen=True, slots=True)
class Trust:
    visit_weight: float
    survival: float
    useful: float

    def explain(self):
        return (
            f"visit-clock weight {self.visit_weight:.3f}, "
            f"survival across gap {self.survival:.3f}, useful repeats {self.useful:.2f}"
        )


@dataclass(frozen=True, slots=True)
class Reading(Plain):
    gap: int = 0
    clocks: tuple[Trust, ...] = (Trust(0.5, 0.0, 0.0),)

    @property
    def visit_weight(self):
        return sum(t.visit_weight for t in self.clocks) / len(self.clocks)

    @property
    def useful(self):
        return sum(t.useful for t in self.clocks) / len(self.clocks)

    def explain(self):
        prefix = (
            f"rates {tuple(round(p, 3) for p in self.rates)} after {self.visits} visits; gap {self.gap}, "
        )
        if len(self.clocks) == 1:
            return prefix + self.clocks[0].explain()
        return prefix + "; ".join(f"action {a}: {t.explain()}" for a, t in enumerate(self.clocks))


class Lifetimes:
    """One bounded belief per scene. Read the global action count, never set it.

    Each action's rate can be replaced independently. The clocks can
    be common to both actions or estimated separately. The conditional
    rate tables are identical; only the evidence used to weight them
    differs.
    """

    def __init__(self, motion, laws, *, separate=False):
        self.motion = motion
        self.laws = tuple(laws)
        if not self.laws:
            raise ValueError("At least one clock is required")
        self.records = [Record() for _ in self.laws]
        prior = (1 / len(self.laws),) * len(self.laws)
        self.beliefs = [prior, prior] if separate else [prior]
        self.last = None
        self.visits = 0

    @property
    def gap(self):
        return 0 if self.last is None else self.motion.events - self.last

    def index(self, a):
        return a if len(self.beliefs) > 1 else 0

    def retained(self, weights):
        gap = self.gap
        return tuple(w * law.survival(gap) for w, law in zip(weights, self.laws))

    @property
    def mass(self):
        # Integrate over clocks before asking what the next win or loss
        # would teach us. A query changes neither beliefs nor exposure.
        retained = [self.retained(b) for b in self.beliefs]
        rows = []
        for a in range(2):
            kept = retained[self.index(a)]
            fresh = 1 - sum(kept)
            rows.append(
                tuple(
                    fresh * prior + sum(w * r.rows[a][j] for w, r in zip(kept, self.records))
                    for j, prior in enumerate(PRIOR)
                )
            )
        return tuple(rows)

    @property
    def view(self):
        retained = [self.retained(b) for b in self.beliefs]
        rates = tuple(
            0.5 + sum(w * (r.rates[a] - 0.5) for w, r in zip(retained[self.index(a)], self.records))
            for a in range(2)
        )
        reports = []
        for weights, kept in zip(self.beliefs, retained):
            local = sum(w for w, h in zip(weights, self.laws) if h.visits)
            # Same maximum as the previous .98 discount.
            useful = min(49.0, sum(w * r.count for w, r in zip(kept, self.records)))
            reports.append(Trust(local, sum(kept) if self.visits else 0.0, useful))
        return Reading(rates, self.visits, gap=self.gap, clocks=tuple(reports))

    def observe(self, action, won):
        if self.last is not None and self.gap < 1:
            raise RuntimeError("Two observations at one decision")
        k = self.index(action)
        masses = [
            w * r.observe(h.survival(self.gap), action, won)
            for w, r, h in zip(self.beliefs[k], self.records, self.laws)
        ]
        z = sum(masses)
        self.beliefs[k] = tuple(w / z for w in masses)
        self.visits += 1
        self.last = self.motion.events


class LifeAgent(SeasonAgent):
    """Replace ordinary rates and their estimate of useful future visits."""

    def memory_type(self, renewal):
        return Lifetimes(self.motion, clocks(renewal))

    def useful_repeats(self, origin, forecast):
        return forecast.plain.useful


class SeparateAgent(LifeAgent):
    """Stable payoffs on this action need not imply stability of its rival."""

    def memory_type(self, renewal):
        return Lifetimes(self.motion, clocks(renewal), separate=True)

    def useful_repeats(self, origin, forecast):
        return tuple(t.useful for t in forecast.plain.clocks)
