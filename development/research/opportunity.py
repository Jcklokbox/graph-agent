"""An experiment must buy a *decision*, not just another observation.

Two actions, binary rewards. Value repeated visits to the current learned
region, allowing the next choice to depend on each possible answer. Only
learn() ever adds an event. No training clock, episode length or switch.
"""

from dataclasses import dataclass
from functools import lru_cache

from research.distinctions import Counts, Distinctions, Question


def means(counts):
    """Separate action forecasts, including while a pooled fit is cheaper."""
    return tuple((wins + 0.5) / (losses + wins + 1) for losses, wins in counts)


def after(counts, action, won):
    losses, wins = counts[action]
    changed = (losses + 1 - won, wins + won)
    return (counts[0], changed) if action else (changed, counts[1])


@lru_cache(maxsize=32768)
def returns(counts: Counts, visits: int):
    """Total predicted reward for each possible *first* action, then acting optimally.

    The cache is just arithmetic on immutable counts; no observations, seeds
    or fitted models. Each branch has its own next choice (max inside the sum).
    """
    if type(visits) is not int or visits < 1:
        raise ValueError("Expected a positive number of visits")
    now = means(counts)
    if visits == 1:
        return now
    result = []
    for a, p in enumerate(now):
        loss = max(returns(after(counts, a, 0), visits - 1))
        win = max(returns(after(counts, a, 1), visits - 1))
        result.append(p + (1 - p) * loss + p * win)
    return tuple(result)


def leaders(scores):
    """Do not resolve numerical roundoff in favor of one action."""
    return tuple(a for a, score in enumerate(scores) if max(scores) - score <= 1e-10)


@dataclass(frozen=True, slots=True)
class Offer:
    """A pre-outcome comparison, in units of expected reward over visits."""

    conditions: tuple[tuple[int, int], ...]
    since: int | None
    counts: Counts
    visits: int
    now: tuple[float, float]
    scores: tuple[float, float]

    @property
    def ties(self):
        return leaders(self.scores)

    def cost(self, action):
        return max(self.now) - self.now[action]

    def gain(self, action):
        """Future gain versus repeating today's best, not versus seeing no other evidence."""
        return max(0.0, self.scores[action] - self.now[action] - (self.visits - 1) * max(self.now))

    def replies(self, action):
        if self.visits == 1:
            return ()
        return tuple(leaders(returns(after(self.counts, action, y), self.visits - 1)) for y in (0, 1))

    def explain(self, action):
        path = ", ".join(f"sensor {j}={v}" for j, v in self.conditions) or "all observations"
        suffix = "" if self.since is None else f", since event {self.since}"
        lines = [f"Action {action}: {self.visits} local visits; {path}{suffix}."]
        for a in (0, 1):
            line = (
                f"  {a}: losses/wins {self.counts[a]}, now {self.now[a]:.5f}, "
                f"cost {self.cost(a):.5f}, future gain {self.gain(a):.5f}, total {self.scores[a]:.5f}"
            )
            if self.visits > 1:
                loss, win = self.replies(a)
                line += f"; next in plan after loss {loss}, after win {win}"
            lines.append(line)
        return "\n".join(lines)


def compare(tree, origin, visits):
    """Freeze only the local partition and time cut during this calculation."""
    path = []
    while isinstance(tree, Question):
        bit = origin[tree.sensor]
        path.append((tree.sensor, bit))
        tree = tree.children[bit]
    counts = tree.current.counts
    return Offer(tuple(path), tree.since, counts, visits, means(counts), returns(counts, visits))


@dataclass(frozen=True, slots=True)
class Choice:
    action: int
    offer: Offer

    @property
    def scores(self):
        return self.offer.scores

    def explain(self):
        return self.offer.explain(self.action)


class Opportunity(Distinctions):
    """Replan after each actual reward; visits is fixed, not time left in the task."""

    def __init__(self, sensors, seed, *, visits=6, **options):
        super().__init__(sensors, seed, **options)
        if type(visits) is not int or visits < 1:
            raise ValueError("Expected a positive number of visits")
        self.visits = visits

    def offer(self, origin):
        return compare(self.model(), origin, self.visits)

    def scores(self, origin):
        return self.offer(origin).scores

    def _decide(self, origin):
        offer = self.offer(origin)
        ties = offer.ties
        action = ties[0] if len(ties) == 1 else int(self.rng.integers(2))
        return Choice(action, offer)
