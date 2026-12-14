"""Which part of my last visit predicts the payoff on this one?

Four ways to pool the same observed outcomes, separately for each
current action. No action is designated as taking, waiting or renewing.
"""

from collections import Counter
from dataclasses import dataclass
from math import exp, log

from research.revision_agent import Plain
from research.signal_agent import Table

# Bit 0 separates the previous local action. Bit 1 separates absences.
FORMS = ("neither", "choice", "gap", "both")
HALF = (0.5, 0.5)


def counts(cell):
    """Wins / observations, excluding the prior and unchosen actions."""
    if cell is None:
        return "0/0"
    return f"{cell.wins}/{cell.wins + cell.losses}"


def bucket(gap):
    """1, 2-3, 4-7, ..., 128+. A bounded, supplied time vocabulary."""
    if gap < 1:
        raise ValueError("A return needs an intervening decision")
    return min(gap.bit_length() - 1, 7)


def key(form, previous, absence):
    return form, previous if form & 1 else None, absence if form & 2 else None


class Evidence:
    """Compare predictive likelihoods, not fitted rates after the fact."""

    def __init__(self):
        self.log_mass = [0.0] * len(FORMS)
        self.cells = {}

    @property
    def weights(self):
        top = max(self.log_mass)
        masses = [exp(x - top) for x in self.log_mass]
        z = sum(masses)
        return tuple(v / z for v in masses)

    def observe(self, previous, absence, won):
        for form in range(len(FORMS)):
            cell = self.cells.setdefault(key(form, previous, absence), Table())
            p = cell.mean()
            self.log_mass[form] += log(p if won else 1 - p)
            cell.observe(won)

    def predict(self, previous, absence):
        result = 0.0
        for form, weight in enumerate(self.weights):
            cell = self.cells.get(key(form, previous, absence))
            result += weight * (0.5 if cell is None else cell.mean())
        return result

    def draw(self, rng):
        # One form and one value per shared cell for the entire plan.
        # Independent draws for two identical cells could invent an effect.
        form = rng.choices(range(len(FORMS)), weights=self.weights)[0]
        saved = {}

        def rate(previous, absence):
            k = key(form, previous, absence)
            if k not in saved:
                saved[k] = self.cells.get(k, Table()).sample(rng)
            return saved[k]

        return FORMS[form], rate


@dataclass(frozen=True, slots=True)
class Return:
    absence: int
    count: int
    after_zero: tuple[float, float]
    after_one: tuple[float, float]


def advantage(rows):
    """Relative value of returning after action 1 instead of action 0.

    For the fitted stationary two-state process the next state is the
    action taken now. On each return we observe the new gap BEFORE
    choosing. Solve the difference of the two average-reward equations.
    The residual is nonincreasing and bracketed by -1 and +1.
    """
    total = sum(r.count for r in rows)

    def residual(d):
        value = 0.0
        for r in rows:
            a, b = r.after_zero
            c, e = r.after_one
            value += r.count * (max(c, e + d) - max(a, b + d))
        return value - total * d

    eps = 1e-14 * total
    if not total or abs(residual(0.0)) <= eps:
        return 0.0
    left, right = (-1.0, 0.0) if residual(0.0) < 0 else (0.0, 1.0)
    # Choose the root nearest zero when two recurrent classes tie.
    for _ in range(40):
        d = (left + right) / 2
        y = residual(d)
        if y > eps or (abs(y) <= eps and d < 0):
            left = d
        else:
            right = d
    return (left + right) / 2


@dataclass(frozen=True, slots=True)
class Estimate(Plain):
    previous: int | None = None
    gap: int = 0
    uses: tuple[float, float] = HALF
    pauses: tuple[float, float] = HALF

    def explain(self):
        def show(pair):
            return tuple(round(p, 3) for p in pair)

        return (
            f"last action here {self.previous}, gap {self.gap}, rates {show(self.rates)}; "
            f"weight on last action {show(self.uses)}, gap {show(self.pauses)}"
        )


@dataclass(frozen=True, slots=True)
class Plan:
    rates: tuple[float, float]
    forms: tuple[str, str]
    rows: tuple[Return, ...]

    @property
    def difference(self):
        return advantage(self.rows)


class Effects:
    """Local memory. Only the public count of real decisions is shared."""

    def __init__(self, motion):
        self.motion = motion
        self.actions = Evidence(), Evidence()
        self.gaps = Counter()
        self.last = self.previous = None
        self.visits = 0

    @property
    def gap(self):
        return 0 if self.last is None else self.motion.events - self.last

    def evidence(self):
        lines = [f"Visits {self.visits}; wins/trials after first visit by previous action (0, 1)"]
        for a, law in enumerate(self.actions):
            forms = ", ".join(f"{form} {v:.3f}" for form, v in zip(FORMS, law.weights))
            lines.append(f"Action {a}: {forms}")
            for gap in sorted(self.gaps):
                row = [counts(law.cells.get(key(3, u, gap))) for u in (0, 1)]
                lines.append(f"  gap bin {gap}: {row[0]}, {row[1]}")
        return "\n".join(lines)

    def means(self, previous, gap):
        absence = bucket(gap)
        return tuple(a.predict(previous, absence) for a in self.actions)

    @property
    def view(self):
        if self.previous is None:
            return Estimate()
        weights = tuple(a.weights for a in self.actions)
        return Estimate(
            self.means(self.previous, self.gap),
            self.visits,
            previous=self.previous,
            gap=self.gap,
            uses=tuple(w[1] + w[3] for w in weights),
            pauses=tuple(w[2] + w[3] for w in weights),
        )

    def plan(self, rng=None):
        if self.previous is None:
            return Plan(HALF, ("unseen", "unseen"), ())
        if rng is None:
            forms = ("mean", "mean")
            predict = tuple(a.predict for a in self.actions)
        else:
            forms, predict = zip(*(a.draw(rng) for a in self.actions))

        def rates(previous, absence):
            return tuple(f(previous, absence) for f in predict)

        now = rates(self.previous, bucket(self.gap))
        future = tuple(Return(g, n, rates(0, g), rates(1, g)) for g, n in sorted(self.gaps.items()))
        return Plan(now, forms, future)

    def observe(self, action, won):
        if self.previous is not None:
            g = bucket(self.gap)
            self.actions[action].observe(self.previous, g, won)
            self.gaps[g] += 1
        # The first visit has no local predecessor. It seeds the next
        # comparison; its outcome is still real for the other predictors.
        self.last = self.motion.events
        self.previous = action
        self.visits += 1
