"""What can I do differently after I see the outcome?

A second, two-decision actor. It receives only a binary sensor tuple and
a final binary reward. By default the other sensors are exogenous. Set linked=True to
learn how strongly each action predicts the next sensory frame. With
revise_links=True a failed local map can also be reopened.
No episode boundaries and no named cue, probe action or price.
"""

from collections import Counter
from dataclasses import dataclass
from math import exp, log, log1p
from random import Random


class Table:
    def __init__(self):
        self.losses = self.wins = 0

    def mean(self):
        return (self.wins + 0.5) / (self.wins + self.losses + 1)

    def sample(self, rng):
        return rng.betavariate(self.wins + 0.5, self.losses + 0.5)

    def observe(self, y):
        self.losses += 1 - y
        self.wins += y


@dataclass(slots=True)
class Doubt:
    """Compare the live predictor with a reference starting at any prior event.

    Use a fair coin for rewards. For arrivals use a distribution chosen
    from the previous history before learning the observed destination.

    Give a putative break at k prior mass 1/(k(k+1)), summing to one over
    all dates. Every older alternative gets the same incremental ratio.
    Missing future starts are not used to trigger a restart.
    """

    age: int = 0
    log_lead: float = 0.0  # predictor versus the reference throughout
    log_ratio: float = float("-inf")  # changed versus unchanged predictor

    @property
    def evidence(self):
        # A poor initial fit alone is not evidence that a *good* fit broke.
        return self.log_ratio + min(self.log_lead, 0.0)

    def observe(self, probability, reference=0.5):
        self.age += 1
        advantage = log(probability / reference)
        self.log_lead += advantage
        first = -log(self.age * (self.age + 1))
        hi, lo = max(first, self.log_ratio), min(first, self.log_ratio)
        self.log_ratio = hi + log1p(exp(lo - hi)) - advantage
        return self.evidence > log(20)  # 20:1 against both uninterrupted alternatives


def weight(log_odds):
    return 1 / (1 + exp(-max(-700.0, log_odds)))


class MotionEvidence:
    """Does the chosen action predict a destination beyond the current frame?

    Pool actions or separate them. Both forecast before updating, with
    unit prior mass spread uniformly over all binary frames. This is
    predictive evidence, not proof of control under hidden confounding.
    """

    def __init__(self, sensors, *, revise=False):
        self.doubts = {} if revise else None
        self.revisions = []
        self.events = 0
        self.prior = 2.0 ** (-sensors)
        self.log_ratio = 0.0
        self.by_origin = Counter()
        self.separate = {}
        self.shared = {}

    def _changed(self, x, a, y, pooled, separate):
        # If the old map broke, previously reachable places might now
        # be equally likely. Reserve one prior count for novel places.
        whole = self.shared[x]
        n = whole.total()
        reference = (self.prior + (n / len(whole) if y in whole else 0)) / (n + 1)
        w = weight(self.by_origin[x])
        forecast = (1 - w) * pooled + w * separate
        doubt = self.doubts.setdefault(x, Doubt())
        if not doubt.observe(forecast, reference):
            return False
        self.revisions.append((self.events, x, a, y, forecast, reference, doubt.evidence))
        del self.doubts[x]
        return True

    def learn(self, x, a, y):
        self.events += 1
        whole = self.shared.setdefault(x, Counter())
        part = self.separate.setdefault((x, a), Counter())
        pooled = (whole[y] + self.prior) / (whole.total() + 1)
        separate = (part[y] + self.prior) / (part.total() + 1)
        if self.doubts is not None and self._changed(x, a, y, pooled, separate):
            # Only outgoing edges here. Do not erase rewards at either end.
            self.log_ratio -= self.by_origin.pop(x, 0.0)
            whole.clear()
            part.clear()
            self.separate.pop((x, 1 - a), None)
            gain = 0.0  # On a fresh map both forecasts have the same prior.
        else:
            gain = log(separate / pooled)
        self.log_ratio += gain
        self.by_origin[x] += gain
        whole[y] += 1
        part[y] += 1

    def masses(self, x, a):
        """Blend observed frequencies, in units of total visits to this origin.

        When a has not been tried we have no separate frequency yet. The
        support is the observed destinations, not every possible bit pattern.
        """
        whole = self.shared[x]
        part = self.separate.get((x, a))
        if not part:
            return whole.copy()
        w = weight(self.by_origin[x])
        n, m = whole.total(), part.total()
        return {y: (1 - w) * count + w * (n * part[y] / m) for y, count in whole.items()}


class Law:
    """Does the preceding action and its observed consequence matter here?"""

    def __init__(self):
        self.shared = Table()
        self.by_event = {}
        self.log_odds = 0.0

    @property
    def split(self):
        return weight(self.log_odds)

    def learn(self, previous, won):
        cell = self.by_event.setdefault(previous, Table())
        a, b = self.shared.mean(), cell.mean()
        self.log_odds += log(b / a if won else (1 - b) / (1 - a))
        self.shared.observe(won)
        cell.observe(won)

    def predict(self, previous, rng=None):
        cell = self.by_event.get(previous, Table())
        p = self.split
        if rng is not None:
            return (cell if rng.random() < p else self.shared).sample(rng)
        return p * cell.mean() + (1 - p) * self.shared.mean()


class Reopened:
    """Let the next answers arbitrate between old experience and a clean start.

    One pair per frame/action. At a second alarm, keep only the stronger
    forecast before opening another challenger; never nest older models.
    """

    def __init__(self, previous):
        self.old = previous.stronger() if isinstance(previous, Reopened) else previous
        self.fresh = Law()
        self.log_odds = 0.0

    def stronger(self):
        return self.old if self.log_odds > 0 else self.fresh

    def learn(self, previous, won):
        a, b = self.fresh.predict(previous), self.old.predict(previous)
        self.log_odds += log(b / a if won else (1 - b) / (1 - a))
        self.old.learn(previous, won)
        self.fresh.learn(previous, won)

    def predict(self, previous, rng=None):
        p = weight(self.log_odds)
        if rng is not None:
            law = self.old if rng.random() < p else self.fresh
            return law.predict(previous, rng)
        return p * self.old.predict(previous) + (1 - p) * self.fresh.predict(previous)


@dataclass(frozen=True, slots=True)
class Reply:
    destination: tuple[int, ...]
    visits: int
    probability: float
    after_loss: tuple[float, float]
    after_win: tuple[float, float]


@dataclass(frozen=True, slots=True)
class Option:
    now: float
    committed: float
    adaptive: float
    replies: tuple[Reply, ...] = ()

    @property
    def information(self):
        return self.adaptive - self.committed


@dataclass(frozen=True, slots=True)
class SignalOffer:
    origin: tuple[int, ...]
    previous: tuple[int, int] | None
    options: tuple[Option, Option]
    sampled: bool
    anticipates: bool

    @property
    def now(self):
        return tuple(o.now for o in self.options)

    @property
    def scores(self):
        return tuple(o.now + (o.adaptive if self.anticipates else o.committed) for o in self.options)

    @property
    def ties(self):
        scores = self.scores
        return tuple(a for a, score in enumerate(scores) if max(scores) - score <= 1e-10)

    def explain(self, action):
        lines = [
            (
                f"Action {action} at {self.origin}, previous action/reward {self.previous}; "
                f"sampled immediate law={self.sampled}, anticipate={self.anticipates}"
            )
        ]
        for a, option in enumerate(self.options):
            lines.append(
                f"  {a}: now {option.now:.4f}, precommitted {option.committed:.4f}, "
                f"answer worth {option.information:.4f}; score {self.scores[a]:.4f}"
            )
            for reply in option.replies:
                loss = tuple(round(v, 3) for v in reply.after_loss)
                win = tuple(round(v, 3) for v in reply.after_win)
                lines.append(
                    f"    {reply.destination} ({reply.visits} visits, p={reply.probability:.3f}): "
                    f"next actions after loss {loss}, after win {win}"
                )
        return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class Decision:
    action: int
    offer: SignalOffer

    @property
    def scores(self):
        return self.offer.scores

    def explain(self):
        return self.offer.explain(self.action)


def values(p, loss, win):
    """Same arrival; choose the next action before vs after seeing this reward."""
    committed = max((1 - p) * l + p * w for l, w in zip(loss, win))
    adaptive = (1 - p) * max(loss) + p * max(win)
    return committed, adaptive


class BinaryLoop:
    """Choose from an offer; learn exactly the one real consequence.

    The forecast, not the environment, supplies the previous-event memory.
    Implement offer(origin, rng) and _record(origin, action, won, destination).
    """

    def _bits(self, x):
        if len(x) != self.sensors + 1 or any(v not in (0, 1) for v in x[:-1]):
            raise ValueError("Expected binary sensors before a final reward")
        return tuple(map(int, x[:-1]))

    def step(self, x):
        if self.pending is not None:
            raise RuntimeError("Learn the previous consequence first")
        origin = self._bits(x)
        offer = self.offer(origin, self.rng if self.sample else None)
        ties = offer.ties
        a = self.rng.randrange(2) if len(ties) == 2 else ties[0]
        self.last_decision = Decision(a, offer)
        self.pending = origin, a
        return a

    def learn(self, y):
        if self.pending is None:
            raise RuntimeError("No previous action")
        destination = self._bits(y)
        if y[-1] not in (0, 1):
            raise ValueError("Expected binary reward")
        origin, a = self.pending
        won = int(y[-1])
        self._record(origin, a, won, destination)
        self.pending = None


class SignalAgent(BinaryLoop):
    """Compare acting now with paying to condition the next choice on the answer."""

    def __init__(
        self,
        sensors,
        seed=0,
        *,
        sample=True,
        anticipate=True,
        revision="shared",
        linked=False,
        revise_links=False,
    ):
        self.sensors = sensors
        self.rng = Random(seed)
        self.sample = sample
        self.anticipate = anticipate
        if revision not in ("shared", "local", "frame", "path", "reopen", None):
            raise ValueError("Unknown scope of revision")
        self.revision = revision
        self.doubts = {}
        self.restarts = []
        self.events = 0
        self.laws = {}
        if revise_links and not linked:
            raise ValueError("Link revision requires linked=True")
        self.motion = MotionEvidence(sensors, revise=revise_links) if linked else None
        self.links = self.motion.shared if linked else {}
        self.previous = self.pending = self.last_decision = None

    def _predict(self, origin, event, a, rng=None):
        law = self.laws.get((origin, a))
        return (law or Law()).predict(event, rng)

    def option(self, origin, a, rng=None):
        # Sample only immediate reward uncertainty, never optimize over a
        # randomly invented response rule at the next observation.
        now = self._predict(origin, self.previous, a, rng)
        arrivals = self.links.get(origin)
        if not arrivals:
            return Option(now, 0.5, 0.5)
        replies = []
        committed = adaptive = 0.0
        n = arrivals.total()
        masses = arrivals if self.motion is None else self.motion.masses(origin, a)
        for destination, count in arrivals.items():
            mass = masses[destination]
            loss = tuple(self._predict(destination, (a, 0), b) for b in (0, 1))
            win = tuple(self._predict(destination, (a, 1), b) for b in (0, 1))
            replies.append(Reply(destination, count, mass / n, loss, win))
            before, after = values(now, loss, win)
            committed += mass * before
            adaptive += mass * after
        return Option(now, committed / n, adaptive / n, tuple(replies))

    def offer(self, origin, rng=None):
        options = tuple(self.option(origin, a, rng) for a in (0, 1))
        return SignalOffer(origin, self.previous, options, rng is not None, self.anticipate)

    def _scope(self, key):
        if self.revision == "local":
            return key
        if self.revision in ("frame", "path"):
            return key[0]
        return None

    def _revise(self, scope):
        if self.revision == "reopen":
            self.laws = {k: Reopened(law) for k, law in self.laws.items()}
        elif self.revision in ("frame", "path"):
            affected = {scope}
            if self.revision == "path":
                # A predecessor which has led *only* here may be the decision
                # where the cost of obtaining this answer is actually paid.
                affected.update(x for x, links in self.links.items() if set(links) == {scope})
            self.laws = {k: law for k, law in self.laws.items() if k[0] not in affected}
            for frame in affected:
                self.doubts.pop(frame, None)
        elif self.revision == "shared":
            self.laws.clear()
        else:
            self.laws.pop(scope, None)
        self.doubts.pop(scope, None)

    def _record(self, origin, a, won, destination):
        """Internal update shared with actors that follow another plan on strict choices."""
        self.events += 1
        key = origin, a
        if self.revision is not None:
            scope = self._scope(key)
            doubt = self.doubts.setdefault(scope, Doubt())
            p = self._predict(origin, self.previous, a)
            if doubt.observe(p if won else 1 - p):
                self.restarts.append((self.events, key, doubt.evidence))
                self._revise(scope)
        self.laws.setdefault(key, Law()).learn(self.previous, won)
        if self.motion is None:
            self.links.setdefault(origin, Counter())[destination] += 1
        else:
            self.motion.learn(origin, a, destination)
        self.previous = a, won
