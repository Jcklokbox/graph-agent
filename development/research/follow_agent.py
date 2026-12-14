"""What if one win is not enough, but it makes another trial worth paying for?

Only the ordinary, independent-rate calculation changes. The model
is frozen throughout this thought experiment. At most one more paid
observation is allowed before choosing a fixed action for the rest.
"""

from dataclasses import dataclass

from research.life_agent import LifeAgent
from research.return_agent import GRID, ReturnOffer, consider, mean, response


def evaluate(rows, lines):
    totals = tuple(b + m * mean(row) for (b, m), row in zip(lines, rows))
    return tuple(consider(rows[a], lines[a], totals[1 - a]) for a in range(2))


def opportunity(trials, uses):
    """Surplus over committing now for all future uses.

    The first future choice EARNS its payoff and reveals one outcome.
    It is not a free test before claiming the first payoff.
    """
    if uses <= 1:
        return 0.0
    best = max(t.before for t in trials)
    return max(t.before - best + (uses - 1) * t.gain for t in trials)


def conditioned(row, won):
    weights = [w * (p if won else 1 - p) for p, w in zip(GRID, row)]
    z = sum(weights)
    return tuple(w / z for w in weights)


@dataclass(frozen=True, slots=True)
class Follow:
    original: float
    after_loss: float
    after_win: float
    correction: float


def revision(rows, lines, trials, uses):
    if uses <= 1:
        return (Follow(0, 0, 0, 0),) * 2
    before = opportunity(trials, uses)
    out = []
    for a, row in enumerate(rows):
        p = mean(row)
        values = []
        for won in (False, True):
            after = list(rows)
            after[a] = conditioned(row, won)
            values.append(opportunity(evaluate(after, lines), uses))
        loss, win = values
        out.append(Follow(before, loss, win, (1 - p) * loss + p * win - before))
    return tuple(out)


@dataclass(frozen=True, slots=True)
class FollowOffer(ReturnOffer):
    follow: tuple[Follow, Follow]

    @property
    def credit(self):
        ordinary = self.current.weights[1]
        return tuple(
            ordinary * max(0.0, self.returns * t.gain + f.correction)
            for t, f in zip(self.trials, self.follow)
        )

    def explain(self, action):
        lines = [super(FollowOffer, self).explain(action)]
        lines.append("One further paid observation allowed; extra value before vs after the current result:")
        for a, f in enumerate(self.follow):
            lines.append(
                f"  {a}: before {f.original:.4f}, after loss/win {f.after_loss:.4f}/{f.after_win:.4f}, "
                f"correction before ordinary weight {f.correction:+.4f}"
            )
        return "\n".join(lines)


class FollowAgent(LifeAgent):
    """Allow one more informative *action*, not a second update today."""

    def offer(self, origin, rng=None):
        d = super().offer(origin, rng)
        model = self.places.get(origin, self.empty).ordinary
        lines = tuple(map(response, d.options))
        extra = revision(model.mass, lines, d.trials, d.returns)
        return FollowOffer(
            d.origin,
            d.previous,
            d.options,
            d.sampled,
            d.anticipates,
            d.current,
            d.anchored,
            d.trials,
            d.returns,
            extra,
        )
