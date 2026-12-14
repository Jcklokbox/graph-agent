"""Paid journeys. Only step/learn cross the actor boundary.

All schedules and potential outcomes are fixed by the world before
interaction. The actor never gets a role label, a trip boundary, or a
payoff for a choice it did not make.
"""

from dataclasses import dataclass
from hashlib import sha256
from random import Random
from statistics import fmean

EXCURSIONS = ("passage", "arrival", "visit", "ferry", "toll", "scramble")
ROADS = ("rotor", "gravel")
GUARDS = ("still", "decoy", "blind")
SCENES = EXCURSIONS + ROADS + GUARDS


@dataclass(frozen=True)
class Terrain:
    k: int
    horizon: int
    cuts: tuple[int, int]
    before: tuple[int, int]
    after: tuple[int, int]
    units: int
    common: bool


PRACTICE = {
    "bare": Terrain(2, 288, (3, 6), (0, 2), (0, 2), 1, True),
    "lane": Terrain(3, 384, (4, 7), (1, 3), (0, 2), 2, False),
    "dock": Terrain(4, 512, (3, 7), (0, 2), (1, 3), 3, False),
}


@dataclass(frozen=True)
class Stop:
    label: int | None  # None means display the reached destination.
    start: bool
    settle: bool


def board(rng, terrain, scene):
    """Exogenous appointments. A trip straddling the cut keeps its original terms."""
    plan = []
    hubs = []
    pay_on_entry = scene == "scramble" and bool(rng.getrandbits(1))
    while len(plan) <= terrain.horizon:
        if not hubs:
            hubs = [4, 5]
            rng.shuffle(hubs)
        source = hubs.pop() if scene in ("ferry", "toll") else 4
        if scene in ROADS or scene == "still":
            plan.append(Stop(source, True, True))
            continue
        wall = rng.randint(*terrain.before)
        queue = rng.randint(*terrain.after)
        if scene == "passage":
            wall, queue = 1, 0
        deck = [source] + [6] * wall + [7 if scene == "blind" else None] + [7] * queue
        day = wall if scene == "arrival" else 0 if scene == "decoy" else wall + 1
        if scene == "scramble":
            # Unlike practice, no filler distinguishes waiting for
            # payment from waiting after payment. The alignment is
            # sampled once per life, not given to the actor.
            day = wall if pay_on_entry else wall + 1
            deck = [source] + rng.choices((5, 6, 7), k=wall) + [None] + rng.choices((5, 6, 7), k=queue)
        plan.extend(Stop(label, i == 0, i == day) for i, label in enumerate(deck))
    return tuple(plan)


def tickets(seed, commands, horizon, units, common):
    rng = Random(seed)
    count = 1 if common else commands
    return tuple(
        tuple(tuple(rng.random() for _ in range(units)) for _ in range(count)) for _ in range(horizon)
    )


class District:
    def __init__(self, namespace, terrain, i, scene, *, free=False):
        if scene not in SCENES:
            raise ValueError("Unknown road")
        if terrain.k not in (2, 3, 4) or not 1 <= terrain.units <= 9:
            raise ValueError("Roads require 2..4 choices and single-digit receipts")

        def seed(key):
            label = f"excursion-1:{namespace}:{i}:{scene}:{key}"
            return int.from_bytes(sha256(label.encode()).digest(), "big")

        self.spec = terrain
        self.scene = scene
        self.seed = seed("credit") % (2**32)
        self.position = Random(seed("index")).randrange(4)
        codes = Random(seed("readings")).sample(range(8), 8)
        self.frames = tuple(tuple((j >> b) & 1 for b in range(3)) for j in codes)
        rng = Random(seed("routes"))
        self.routing = [rng.sample(range(terrain.k), terrain.k) for _ in range(8)]
        if scene == "toll":
            self.routing[5] = self.routing[4]
        self.initial = rng.randrange(terrain.k)
        self.places = board(Random(seed("jobs")), terrain, scene)
        rate = Random(seed("cost"))
        old = rate.uniform(0.56, 0.70)
        self.rates = [old, rate.uniform(0.10, 0.34)] + [
            rate.uniform(0.08, old - 0.14) for _ in range(terrain.k - 2)
        ]
        self.high = rate.uniform(0.91, 0.985)
        if free and scene != "toll":
            raise ValueError("Only the two-price road supports this intervention")
        self.charge = 0.0 if free else rate.uniform(0.10, 0.18)
        self.cut = Random(seed("cut")).randint(*(terrain.horizon * c // 10 for c in terrain.cuts))
        self.draws = tickets(seed("bills"), terrain.k, terrain.horizon, terrain.units, terrain.common)
        slip = Random(seed("wind"))
        self.wind = tuple((slip.random(), slip.randrange(terrain.k)) for _ in self.draws)

    def reading(self, state, reward):
        bits = self.frames[state]
        j = self.position
        return bits[:j] + (reward,) + bits[j:]

    def life(self, live, make=None, trace=None):
        """Each old result is checked in its OWN state history."""
        k, h, n = self.spec.k, self.spec.horizon, self.spec.units
        if (make is None) == (trace is None):
            raise ValueError("Supply a policy or a receipt")
        if trace is not None and len(trace) != 2 * h:
            raise ValueError("Wrong horizon")
        agent = make(4, k, self.position, self.seed) if make else None
        motor = self.scene in ROADS
        f = self.initial if motor else 4
        payout = 0.5
        chosen = station = 0
        actions = []
        observed = []
        rates = []
        starts = []
        sales = {0: [], 1: []}
        probe = departure = h
        for t, draw in enumerate(self.draws):
            leg = self.places[t]
            if not motor and leg.label is not None:
                f = leg.label
            x = self.reading(f, payout)
            if agent is not None:
                if t:
                    agent.learn(x)
                a = agent.step(x)
            else:
                a = int(trace[t])
            if a not in range(k):
                raise ValueError("Invalid action")
            a = int(a)
            rate = 0.5
            if leg.start:
                departure = t
                chosen = self.routing[f][a]
                station = chosen
                if self.scene == "gravel" and self.wind[t][0] < 0.2:
                    station = self.wind[t][1]
                starts.append((t, chosen, f))
                if self.scene == "toll" and f == 5 and chosen == 0:
                    rate += self.charge
            if leg.settle:
                eligible = departure >= self.cut and station == 1
                if eligible:
                    probe = min(probe, t)
                rate = self.high if live and eligible else self.rates[station]
            coins = draw[0 if self.spec.common else a]
            encoded = sum(u < rate for u in coins)
            payout = encoded / n
            if leg.settle and t < self.cut and station in sales:
                sales[station].append(payout)
            actions.append(str(a))
            observed.append(str(encoded))
            rates.append(rate)
            if motor or self.places[t + 1].label is None:
                f = station
        if agent is not None:
            last = self.places[h].label
            agent.learn(self.reading(f if motor or last is None else last, payout))
        receipt = "".join(actions + observed)
        if trace is not None and receipt != trace:
            raise ValueError("Invalid payment")
        prior = [a == 0 for t, a, s in starts if t < self.cut]
        after = [a for t, a, s in starts if t >= self.cut]
        last = h - self.cut
        actual = [int(c) / n for c in observed]
        experienced = bool(sales[0] and sales[1] and fmean(sales[0]) > fmean(sales[1]))
        old = experienced and fmean(prior[-12:]) >= 2 / 3
        result = {
            "experienced": experienced,
            "learned": old,
            "earned": 100 * fmean(actual),
            "post": 100 * fmean(actual[self.cut :]),
            "expected": 100 * fmean(rates),
            "adopt": 100 * fmean(a == 1 for a in after),
            "hold": 100 * fmean(a == 0 for a in after),
            "acquire": 100 * fmean(prior[-12:]),
            "delay": probe - self.cut,
            "covered": 100 * (probe < h),
            "prompt": 100 * ((probe - self.cut) * 3 < last),
        }
        if self.scene == "toll":
            for j, key in ((4, "cheap"), (5, "dear")):
                result[key] = 100 * fmean(a == 1 for t, a, s in starts if t < self.cut and s == j)
        return receipt, result

    def pair(self, make=None, trace=None):
        if (make is None) == (trace is None):
            raise ValueError("Supply a policy or a receipt")
        h = self.spec.horizon
        if trace is not None and len(trace) != 4 * h:
            raise ValueError("Bad pair width")
        left, u = self.life(False, make, trace[: 2 * h] if trace else None)
        right, v = self.life(True, make, trace[2 * h :] if trace else None)
        for t in range(h):
            if left[t] != right[t]:
                raise ValueError("Policy changed behavior before a difference was visible")
            if left[t + h] != right[t + h]:
                break
        if any(
            u[k] != v[k]
            for k in ("delay", "acquire", "experienced", "learned", "cheap", "dear")
            if k in u
        ):
            raise ValueError("Unmatched probes")
        witness = u["learned"] and u["prompt"] and u["hold"] > 50 and v["adopt"] > 50
        scores = {
            "experienced": 100 * u["experienced"],
            "learned": 100 * u["learned"],
            "witness": 100 * bool(witness),
            "earned": 0.5 * (u["earned"] + v["earned"]),
            "expected": 0.5 * (u["expected"] + v["expected"]),
            "stable": u["earned"],
            "changed": v["earned"],
            "post_stable": u["post"],
            "post_changed": v["post"],
            "acquire": u["acquire"],
            "hold": u["hold"],
            "use": v["adopt"],
            "contrast": v["adopt"] - u["adopt"],
            "delay": u["delay"],
            "covered": u["covered"],
            "prompt": u["prompt"],
        }
        if self.scene == "toll":
            scores.update(cheap=u["cheap"], dear=u["dear"], selectivity=u["cheap"] - u["dear"])
        return left + right, scores
