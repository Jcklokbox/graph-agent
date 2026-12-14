"""One optional, inspectable policy for a small continuous stream.

Each choice can be priced by sensory forecasts, by a learned path, or
by a demonstrably more predictive partition of paid trips. These are
competing accounts of the same observations, never extra observations.
No task labels, service switches, preset delay, or known landmarks.
"""

from collections import Counter, deque
from dataclasses import dataclass
from math import exp, lgamma, log, sqrt
from operator import index
from random import Random

from ._bills import Bill, MarkQuote, calibrate, probability
from .revisit import RevisitAgent, RevisitDecision, _Claim, _evidence, _ties


def log_marginal(wins, trials):
    """Jeffreys integrated likelihood for an ordered string of outcomes."""
    if not trials:
        return 0.0
    return lgamma(wins + 0.5) + lgamma(trials - wins + 0.5) - lgamma(trials + 1.0) - 2 * lgamma(0.5)


def split(wins, trials):
    """Log evidence that choices have different rates rather than one shared rate."""
    parts = sum(log_marginal(w, n) for w, n in zip(wins, trials, strict=True))
    return parts - log_marginal(sum(wins), sum(trials))


def suffix(trail, frame):
    for i, (key, *_) in enumerate(reversed(trail), 1):
        if key == frame:
            return list(trail)[-i:]
    return None


@dataclass(frozen=True, slots=True)
class Offer:
    departure: tuple
    visit: tuple
    premium: tuple
    support: float
    links: tuple = ()

    @property
    def scores(self):
        return tuple(x + y + z for x, y, z in zip(self.departure, self.visit, self.premium, strict=True))


@dataclass(frozen=True, slots=True)
class PathQuote:
    action: int
    basis: object
    offer: Offer
    arrival_odds: float

    @property
    def scores(self):
        return self.offer.scores

    @property
    def before_age(self):
        return tuple(x + y for x, y in zip(self.offer.departure, self.offer.visit, strict=True))

    @property
    def recheck(self):
        return not set(_ties(self.before_age)).intersection(_ties(self.scores))

    def explain(self):
        note = [f"Choice {self.action}, basis {self.basis}, explicit age reversed choice: {self.recheck}."]
        for a, score in enumerate(self.scores):
            via = f", via {self.offer.links[a]}" if self.offer.links else ""
            note.append(
                f"{a}: local {self.offer.departure[a]:+.3f}, credit {self.offer.visit[a]:+.3f}, "
                f"age {self.offer.premium[a]:+.3f} = {score:.3f}{via}"
            )
        return "\n".join(note)


def on_arrival(site, arrivals, moment, price, missed):
    value = []
    age = []
    for a, row in enumerate(site.exits):
        v = b = 0.0
        if site.count[a]:
            for to, c in row.items():
                reading = arrivals[to]
                v += c * reading.rate(moment)
                b += c * sqrt(moment - reading.last)
            value.append(v / site.count[a])
            age.append(price * b / site.count[a])
        else:
            value.append(0.5)
            age.append(price * sqrt(missed[a]))
    return Offer((0.0,) * len(value), tuple(value), tuple(age), probability(site.log_odds))


class Memory:
    def __init__(self, retention):
        self.row = _Claim(1)
        self.last = 0
        self.retention = retention

    def rate(self, t):
        self.row.survival[0] = self.retention ** (t - self.last)
        return self.row.rate(0)

    def pay(self, t, r):
        support = log(_evidence(self.rate(t), r))
        self.row.visit(0, r, self.retention)
        self.last = t + 1
        return support


class Ledger:
    """Select the event whose observation was most affected by the action.

    Counters compare its frequency after this particular departure with
    its frequency after all competing departures *from the same place*.
    The selected event can move in time. Reward plays no part in locating it.
    """

    def __init__(self, n):
        self.n = n
        self.visits = 0
        self.count = [0] * n
        self.all = Counter()
        self.by_action = [Counter() for _ in range(n)]
        self.bills = {}
        self.previous = ()

    def focus(self, a, first):
        self.visits += 1
        self.count[a] += 1
        row = self.by_action[a]
        self.all.update(first.keys())
        row.update(first.keys())

        def lift(frame):
            same = (row[frame] + 0.5) / (self.count[a] + 1.0)
            other = (self.all[frame] - row[frame] + 0.5) / (self.visits - self.count[a] + 1.0)
            return same - other

        return first[max(first, key=lift)] if first else 0

    def close(self, path, retention):
        _, a, _, _ = path[0]
        first = {}
        for i in range(1, len(path)):
            first.setdefault(path[i][0], i)
        target = self.focus(a, first)
        if len(path) == 1:
            # A self-transition reaches the origin immediately. A
            # delayed return never counts as an immediate self-loop.
            f = path[0][0]
            self.all[f] += 1
            self.by_action[a][f] += 1
        slots = {"now": 0, "tail": -1}
        slots.update(first)
        slots.update({"target": target, "entry": max(0, target - 1)})
        for key, i in slots.items():
            if key not in self.bills:
                self.bills[key] = Bill(self.n)
            # Absolute event rows compete to price the route. Only
            # alignments available on *every* trip can learn a split.
            marks = self.previous if isinstance(key, str) else ()
            self.bills[key].observe(a, path[i][2], retention, marks, path[i][3])
        self.previous = tuple(first)

    def conditional(self, price, average):
        slots = ("now", "tail", "entry", "target")
        candidates = ((k, *self.bills[k].split()) for k in slots)
        slot, gain, key = max(candidates, key=lambda x: x[1])
        gain -= log(len(slots))
        if gain <= 0 or key is None:
            return None
        return self.bills[slot].quote(slot, key, key in self.previous, gain, price, average)

    def offer(self, agent, row):
        # A location that only occurs under one departure cannot by
        # itself represent a choice between all departures.
        bills = {k: b for k, b in self.bills.items() if not isinstance(k, tuple) or b.count * 2 > self.visits}
        logits = {}
        for k, b in bills.items():
            evidence = b.support
            if k == "entry":
                evidence += min(agent.arrival, 0)
            if k == "target":
                evidence -= max(agent.arrival, 0)
            if k == "now":
                evidence += log(2)
            logits[k] = evidence
        peak = max(logits.values())
        votes = {k: exp(z - peak) for k, z in logits.items()}
        scale = sum(votes.values())
        amount = [0.0] * self.n
        for k, weight in votes.items():
            for a in range(self.n):
                amount[a] += weight / scale * bills[k].personal.rate(a)
        age = tuple(agent.price * sqrt(m) for m in row.missed)
        return max(votes, key=votes.get), Offer((0.0,) * self.n, tuple(amount), age, 1 / scale)

    def graph(self):
        """Infer which first observations each choice makes accessible."""
        if not self.all or sum(z > 0 for z in self.count) < 2:
            return None
        weights = []
        for frame, n in self.all.items():
            hits = [r[frame] for r in self.by_action]
            support = probability(split(hits, self.count) - log(len(self.all)))
            weights.append((frame, support, hits))
        confidence = max(x[1] for x in weights)
        if confidence < 0.9:
            return None
        links = []
        for a, n in enumerate(self.count):
            if not n:
                links.append(None)
                continue

            def lift(item, a=a, n=n):
                _, credibility, h = item
                return credibility * (h[a] - n * sum(h) / self.visits)

            best = max(weights, key=lift)
            links.append(best[0] if lift(best) > 0 else None)
        return links, confidence

    def quote(self, agent, row, route, frame):
        mapping = self.graph()
        if not mapping:
            return self.offer(agent, row)
        links, confidence = mapping
        current = self.bills["now"]
        direct = probability(current.support)
        entry = probability(agent.arrival)
        # Reuse the departure counts. Include today's reading once,
        # since today's choice is still pending.
        targets = tuple(dict.fromkeys(dest for dest in links if dest is not None))
        pace = sum(sum(agent.sites[g].count) + (g == frame) for g in targets) / agent.events
        accounts = (
            (entry, agent.incoming, calibrate(agent.incoming, targets)),
            (1 - entry, agent.outgoing, calibrate(agent.outgoing, targets)),
        )
        ages = []
        travel = []
        immediate = []
        for a, dest in enumerate(links):
            age = row.missed[a]
            price = 0.5
            overlap = 0.0
            if dest is not None:
                price = 0
                predicted = 0
                for weight, data, prices in accounts:
                    account = data[dest]
                    elapsed = (agent.events - account.last) * pace
                    predicted += elapsed * weight
                    price += weight * (0.5 + (prices.get(dest, 0.5) - 0.5) * agent.retention**elapsed)
                age = predicted
                # If an entry payment could also be the immediate
                # response, shrink the latter by their expected overlap.
                overlap = entry * route.exits[a].get(dest, 0) / route.count[a]
            immediate.append((1 - overlap) * direct * (current.personal.rate(a) - current.shared.rate(0)))
            travel.append(price)
            ages.append(agent.price * sqrt(age))
        return "link", Offer(tuple(immediate), tuple(travel), tuple(ages), confidence, tuple(links))


def use_delayed_estimate(book, basis):
    """Observed motion gives prior odds of 9:1 rather than 1:9.

    Can the departure predict a later outcome better than a pooled guess?
    Contrast the average evidence across eligible payment alignments with
    the stronger of an immediate estimate and a neutral account. The paths
    overlap: this is a decision rule, not a calibrated posterior.
    """
    motion = basis in ("link", "arrival")
    direct = book.bills.get("now")
    if direct is None or basis == "local":
        return motion
    delayed = [0.0]
    for key, bill in book.bills.items():
        common = not isinstance(key, tuple) or bill.count * 2 > book.visits
        if key != "now" and common:
            delayed.append(bill.support)
    peak = max(delayed)
    later = peak + log(sum(exp(s - peak) for s in delayed) / len(delayed))
    earlier = max(0.0, direct.support)
    return later - earlier > (-log(9) if motion else log(9))


@dataclass(frozen=True, slots=True)
class Decision:
    """The actual choice and alternatives, captured before the payment."""

    action: int
    ordinary: RevisitDecision
    route: PathQuote | None
    marked: MarkQuote | None

    @property
    def chosen(self):
        return self.marked or self.route or self.ordinary

    @property
    def scores(self):
        return self.chosen.scores

    @property
    def ties(self):
        return _ties(self.scores)

    @property
    def recheck(self):
        return self.chosen.recheck

    def explain(self):
        if self.marked:
            fallback = self.route or self.ordinary
            return (
                f"Choose {self.action}; split account instead of proposal {fallback.action}.\n"
                + self.marked.explain()
            )
        if self.route:
            return f"Route account instead of proposal {self.ordinary.action}.\n" + self.route.explain()
        return "Ordinary account.\n" + self.ordinary.explain()


class ContextAgent(RevisitAgent):
    """Reuse the ordinary sites and histories; learn from one actual action.

    Look back at most 32 paid steps for the previous occurrence of a
    reading. Among intermediate readings ask what the last action there
    made likely. Do not equate time in transit with opportunities to test
    an alternative. If the preceding trip predicts today's differences,
    a command preferred under another cue can warrant a real, local check
    of a below-average return. Movements can redistribute attention
    between stale alternatives. Only paid steps change the reference rate.

    Intended for small recurrent worlds. Markers and locations can grow
    quadratically in the number of distinct sensor readings.
    """

    def __init__(self, n_inputs, n_actions, value_index, seed=0, *, price=0.04, retention=0.95):
        super().__init__(n_inputs, n_actions, value_index, seed, price=price, retention=retention)
        self.trail = deque(maxlen=32)
        self.incoming, self.outgoing, self.trips = {}, {}, {}
        self.arrival = 0.0
        self.average = 0.0
        self.next_frame = None
        self._identity = self.views.keys.index(tuple(range(self.d)))
        self._route_rng = Random(index(seed))  # Keep motion ties off the sensor clock.

    def _route(self, f, book, trip):
        site = self.sites[f]
        row = self.views.rows[self._identity]
        if min(self.arrival, site.log_odds) > log(9):
            key, offer = "arrival", on_arrival(site, self.incoming, self.events, self.price, row.missed)
        elif trip:
            key, offer = book.quote(self, row, site, f)
        else:
            return None
        if not use_delayed_estimate(book, key):
            return None
        ties = _ties(offer.scores)
        action = ties[0] if len(ties) == 1 else self._route_rng.choice(ties)
        return PathQuote(action, key, offer, self.arrival)

    def step(self, x):
        if self.pending is not None:
            raise RuntimeError("Learn the previous consequence first")
        if self.next_frame is not None and self._frame(x) != self.next_frame:
            raise ValueError("The next step must start at the observed arrival")
        action = super().step(x)
        f, _, readings = self.pending
        if f not in self.trips:
            self.trips[f] = Ledger(len(self.views.actions))
        book = self.trips[f]
        trip = suffix(self.trail, f)
        if trip:
            book.close(trip, self.retention)
        else:
            book.previous = ()
        route = self._route(f, book, trip)
        marked = book.conditional(self.price, self.average) if trip else None
        if marked:
            ties = _ties(marked.scores)
            action = ties[0] if len(ties) == 1 else self.rng.choice(ties)
        elif route:
            action = route.action
        self.last_decision = Decision(action, self.last_decision, route, marked)
        self.pending = f, action, readings
        return action

    def learn(self, y):
        if self.pending is None:
            raise RuntimeError("No previous action")
        f, a, _ = self.pending
        to = self._frame(y)
        reward = float(y[self.index])
        super().learn(y)
        self.average += (reward - self.average) / self.events
        if to not in self.incoming:
            self.incoming[to] = Memory(self.retention)
        if f not in self.outgoing:
            self.outgoing[f] = Memory(self.retention)
        t = self.events - 1
        self.arrival += self.incoming[to].pay(t, reward) - self.outgoing[f].pay(t, reward)
        # Store the ordinary prediction that was really available
        # before this particular purchase, not a reconstruction made
        # after seeing the outcome or the return trip.
        forecast = self.last_decision.ordinary.forecast[a]
        self.trail.append((f, a, reward, forecast))
        self.next_frame = to
