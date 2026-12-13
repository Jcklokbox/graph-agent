"""What would a past destination be worth now?

A learned reward partition supplies the first vocabulary of destinations.
Re-read old *observed* transitions in that vocabulary. At another step back,
the learned links can themselves distinguish two otherwise similar arrivals.
There is no feedback from imagined actions.
"""

from dataclasses import dataclass

from research.distinctions import Choice, Distinctions, Question, Region, fit


@dataclass(frozen=True, slots=True)
class Destination:
    conditions: tuple[tuple[int, int], ...]  # (sensor, value) on a path
    value: float  # best current prospect there

    def includes(self, observation):
        return all(observation[j] == value for j, value in self.conditions)


def regions(tree, path=()):
    """Leaves consistent with an existing path; don't ask an already answered question."""
    if isinstance(tree, Region):
        yield path, tree.current
        return
    known = dict(path)
    if tree.sensor in known:
        yield from regions(tree.children[known[tree.sensor]], path)
    else:
        for bit, child in enumerate(tree.children):
            yield from regions(child, path + ((tree.sensor, bit),))


def immediate(table):
    return tuple(table.probabilities(a)[1] for a in (0, 1))


def combine(now, arrivals, outcomes):
    return tuple(
        current + sum(p * outcome.value for p, outcome in zip(probs, outcomes))
        for current, probs in zip(now, arrivals)
    )


def destinations(rewards, shorter=None):
    """Reward alone, or the intersection of reward and shorter-route distinctions."""
    for path, table in regions(rewards):
        now = immediate(table)
        if shorter is None:
            yield Destination(path, max(now))
        else:
            for refined, links in regions(shorter.routes, path):
                arrivals = tuple(links.probabilities(a) for a in (0, 1))
                yield Destination(refined, max(combine(now, arrivals, shorter.outcomes)))


@dataclass(frozen=True, slots=True)
class Plan:
    now: tuple[float, float]
    outcomes: tuple[Destination, ...]
    routes: Question | Region
    arrival: tuple[tuple[float, ...], tuple[float, ...]]

    @property
    def scores(self):
        return combine(self.now, self.arrival, self.outcomes)


@dataclass(frozen=True, slots=True)
class Map:
    rewards: Question | Region
    outcomes: tuple[Destination, ...]
    routes: Question | Region
    shorter: "Map | None"

    def at(self, origin):
        now = immediate(self.rewards.locate(origin).current)
        table = self.routes.locate(origin).current
        return Plan(now, self.outcomes, self.routes, tuple(table.probabilities(a) for a in (0, 1)))


def arrival_labels(history, outcomes):
    """Match each distinct arrival once per fit; keep visit order for possible time cuts."""
    grouped = {}
    labels = []
    for event in history:
        frame = event.destination
        if frame not in grouped:
            grouped[frame] = next(i for i, d in enumerate(outcomes) if d.includes(frame))
        labels.append(grouped[frame])
    return labels


def learn_map(history, rewards, *, horizon=2, observed_only=False, **options):
    """Classify old arrivals by today's prospects, then predict the group reached."""
    if horizon < 2:
        raise ValueError("A route needs at least two decisions")
    shorter = None
    for _ in range(horizon - 1):
        outcomes = tuple(destinations(rewards, shorter))
        labels = arrival_labels(history, outcomes)
        if observed_only and labels:
            # Intersecting two trees can create groups never reached in this history.
            ids = {old: new for new, old in enumerate(sorted(set(labels)))}
            outcomes = tuple(outcomes[old] for old in ids)
            labels = [ids[i] for i in labels]
        routes = fit(history, labels, len(outcomes), **options)
        shorter = Map(rewards, outcomes, routes, shorter)
    return shorter


def plan(history, rewards, origin, **options):
    return learn_map(history, rewards, **options).at(origin)


class Routes(Distinctions):
    """Same search at every edge. Lookahead is specified, not a learned stopping rule."""

    def __init__(self, sensors, seed, *, horizon=2, observed_only=False, **options):
        super().__init__(sensors, seed, **options)
        self.horizon = horizon
        self.observed_only = observed_only
        self.last_plan = None

    def forecast(self, origin):
        return plan(
            self.history,
            self.model(),
            origin,
            horizon=self.horizon,
            observed_only=self.observed_only,
            **self.options,
        )

    def scores(self, origin):
        return self.forecast(origin).scores

    def _decide(self, origin):
        self.last_plan = self.forecast(origin)
        scores = self.last_plan.scores
        return Choice(self._pick(scores), scores, self.model())
