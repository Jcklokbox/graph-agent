"""Small, observable motor graphs. No environment-specific labels or timetable.

A controlled first occurrence can be several choices away, and the
associated payment can be on entry or departure. Remember which route
led there, and how long since someone actually checked that place.
"""

from collections import Counter, deque
from dataclasses import dataclass
from math import exp, lgamma, log, sqrt
from operator import index
from random import Random

from graph_agent.revisit import _Claim, _evidence, _ties


def log_marginal(wins, trials):
    """Jeffreys integrated likelihood for an ordered string of outcomes."""
    if not trials:
        return 0.0
    return lgamma(wins + 0.5) + lgamma(trials - wins + 0.5) - lgamma(trials + 1.0) - 2 * lgamma(0.5)


def split(wins, trials):
    """Log evidence that choices have different rates rather than one shared rate."""
    parts = sum(log_marginal(w, n) for w, n in zip(wins, trials, strict=True))
    return parts - log_marginal(sum(wins), sum(trials))


def probability(log_odds):
    return 1.0 / (1.0 + exp(-log_odds)) if log_odds > 0 else exp(log_odds) / (1.0 + exp(log_odds))


def suffix(trail, frame):
    for i, (key, _, _) in enumerate(reversed(trail), 1):
        if key == frame:
            return list(trail)[-i:]
    return None


@dataclass(frozen=True)
class Offer:
    departure: tuple
    visit: tuple
    premium: tuple
    support: float
    links: tuple = ()

    @property
    def scores(self):
        return tuple(
            x + y + z for x, y, z in zip(self.departure, self.visit, self.premium, strict=True)
        )


@dataclass(frozen=True)
class Vote:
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
        note = [
            f"Choice {self.action}, basis {self.basis}, explicit age reversed choice: {self.recheck}."
        ]
        for a, score in enumerate(self.scores):
            via = f", via {self.offer.links[a]}" if self.offer.links else ""
            note.append(
                f"{a}: local {self.offer.departure[a]:+.3f}, credit {self.offer.visit[a]:+.3f}, "
                f"age {self.offer.premium[a]:+.3f} = {score:.3f}{via}"
            )
        return "\n".join(note)


class Map:
    """Learn which starts have different next observations under different choices."""

    def __init__(self, n, dimension):
        self.common = Counter()
        self.exits = [Counter() for _ in range(n)]
        self.count = [0] * n
        self.mass = 2.0 ** (-dimension)
        self.log_odds = -log(3.0)

    def add(self, a, to):
        separate = (self.exits[a][to] + self.mass) / (1 + self.count[a])
        common = (self.common[to] + self.mass) / (1 + sum(self.count))
        self.log_odds += log(separate / common)
        self.count[a] += 1
        self.exits[a][to] += 1
        self.common[to] += 1

    def propose(self, arrivals, moment, price, missed):
        value = []
        age = []
        for a, row in enumerate(self.exits):
            v = b = 0.0
            if self.count[a]:
                for to, c in row.items():
                    reading = arrivals[to]
                    v += c * reading.rate(moment)
                    b += c * sqrt(moment - reading.last)
                value.append(v / self.count[a])
                age.append(price * b / self.count[a])
            else:
                value.append(0.5)
                age.append(price * sqrt(missed[a]))
        return Offer((0.0,) * len(value), tuple(value), tuple(age), probability(self.log_odds))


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


class Credit:
    """Can the paid option predict this bill better than not knowing the option?"""

    def __init__(self, n):
        self.personal = _Claim(n)
        self.shared = _Claim(1)
        self.support = 0.0
        self.count = 0

    def observe(self, action, reward, retention):
        yes = _evidence(self.personal.rate(action), reward)
        no = _evidence(self.shared.rate(0), reward)
        self.support += log(yes / no) / self.personal.strength
        self.personal.visit(action, reward, retention)
        self.shared.visit(0, reward, retention)
        self.count += 1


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

    def close(self, path, agent):
        _, a, _ = path[0]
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
        if agent.fixed:
            for i in range(1, 4):
                slots[i] = min(i, len(path) - 1)
        else:
            slots.update(first)
            slots.update({"target": target, "entry": max(0, target - 1)})
        for key, i in slots.items():
            if key not in self.bills:
                self.bills[key] = Credit(self.n)
            self.bills[key].observe(a, path[i][2], agent.retention)

    def offer(self, agent, row):
        # A location that only occurs under one departure cannot by
        # itself represent a choice between all departures.
        bills = {
            k: b for k, b in self.bills.items() if not isinstance(k, tuple) or b.count * 2 > self.visits
        }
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

    def quote(self, agent, row, route):
        mapping = self.graph() if agent.transfer else None
        if not mapping:
            return self.offer(agent, row)
        links, confidence = mapping
        current = self.bills["now"]
        direct = probability(current.support) if agent.debit else 0.0
        entry = probability(agent.arrival)
        # One paid visit is one update. Estimate the number of missed
        # opportunities, not elapsed physical ticks, for a remote option.
        pace = sum(agent.observed[g] for g in set(links) if g is not None) / agent.t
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
                for weight, data in ((entry, agent.incoming), (1 - entry, agent.outgoing)):
                    account = data[dest]
                    elapsed = (agent.t - account.last) * pace
                    predicted += elapsed * weight
                    price += weight * (0.5 + (account.row.estimate(0) - 0.5) * agent.retention**elapsed)
                age = predicted
                # If an entry payment could also be the immediate
                # response, shrink the latter by their expected overlap.
                overlap = entry * route.exits[a][dest] / route.count[a]
            immediate.append(
                (1 - overlap) * direct * (current.personal.rate(a) - current.shared.rate(0))
            )
            travel.append(price)
            ages.append(agent.price * sqrt(age))
        return "link", Offer(tuple(immediate), tuple(travel), tuple(ages), confidence, tuple(links))


class RouteAgent:
    """Continuous step/learn interface. One choice, one actual observed bill.

    Well-defined for one to sixteen binary sensors, two to sixteen
    actions and fractional rewards in [0,1]. Intended for *small* worlds
    with recurrent observable landmarks. Never use a future schedule.
    """

    def __init__(
        self,
        n_inputs,
        n_actions,
        value_index,
        seed=0,
        *,
        price=0.04,
        retention=0.95,
        transfer=True,
        debit=True,
        entrant=True,
        fixed=False,
        crossing=True,
    ):
        size, self.n, self.index = map(index, (n_inputs, n_actions, value_index))
        if not (2 <= size <= 17 and 2 <= self.n <= 16 and 0 <= self.index < size):
            raise ValueError("Expected 1..16 binary sensors, 2..16 actions and a valid reward index")
        if not (0 <= price <= 1 and 0 <= retention <= 1):
            raise ValueError("Invalid revisit settings")
        self.d = size - 1
        self.rng = Random(index(seed))
        self.retention, self.price = float(retention), float(price)
        self.trail = deque(maxlen=32)
        self.incoming = {}
        self.outgoing = {}
        self.transit = {}
        self.origin = {}
        self.direct = {}
        self.observed = {}
        self.t = 0
        self.arrival = 0.0
        self.transfer, self.debit, self.entrant = transfer, debit, entrant
        self.fixed, self.crossing = fixed, crossing
        self.pending = self.last_decision = self.next_frame = None

    def frame(self, x):
        if len(x) != self.d + 1 or not 0 <= x[self.index] <= 1:
            raise ValueError("Expected a complete observation with bounded payoff")
        bits = tuple(v for i, v in enumerate(x) if i != self.index)
        if any(v not in (0, 1) for v in bits):
            raise ValueError("Expected binary sensors")
        return tuple(map(int, bits))

    def propose(self, f):
        if f not in self.direct:
            self.direct[f] = _Claim(self.n)
            self.transit[f] = Map(self.n, self.d)
            self.origin[f] = Ledger(self.n)
            self.observed[f] = 0
        self.observed[f] += 1
        row = self.direct[f]
        route = self.transit[f]
        trip = suffix(self.trail, f)
        if trip:
            self.origin[f].close(trip, self)
        if self.entrant and min(self.arrival, route.log_odds) > log(9):
            return "arrival", route.propose(self.incoming, self.t, self.price, row.missed)
        if self.crossing and trip:
            return self.origin[f].quote(self, row, route)
        ordinary = tuple(row.rate(a) for a in range(self.n))
        bonus = tuple(self.price * sqrt(m) for m in row.missed)
        return "local", Offer(ordinary, (0.0,) * self.n, bonus, 0.0)

    def step(self, x):
        if self.pending is not None:
            raise RuntimeError("Learn the previous consequence first")
        f = self.frame(x)
        if self.next_frame is not None and f != self.next_frame:
            raise ValueError("The next step must start at the observed arrival")
        key, offer = self.propose(f)
        ties = _ties(offer.scores)
        action = ties[0] if len(ties) == 1 else self.rng.choice(ties)
        self.last_decision = Vote(action, key, offer, self.arrival)
        self.pending = f, action
        return action

    def learn(self, y):
        if self.pending is None:
            raise RuntimeError("No previous action")
        f, a = self.pending
        to = self.frame(y)
        r = float(y[self.index])
        self.direct[f].visit(a, r, self.retention)
        self.transit[f].add(a, to)
        if f not in self.outgoing:
            self.outgoing[f] = Memory(self.retention)
        if to not in self.incoming:
            self.incoming[to] = Memory(self.retention)
        self.arrival += self.incoming[to].pay(self.t, r) - self.outgoing[f].pay(self.t, r)
        self.trail.append((f, a, r))

        self.t += 1
        self.pending = None
        self.next_frame = to
