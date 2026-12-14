"""Matched cash flows, with all randomness fixed before the first action."""

from dataclasses import dataclass
from hashlib import sha256
from random import Random
from statistics import fmean


@dataclass(frozen=True)
class Region:
    actions: int
    encounters: int
    coins: int
    variety: int
    approach: tuple
    wait: tuple
    separate: bool


REGIONS = {
    "reed": Region(2, 120, 0, 2, (1, 3), (1, 2), False),
    "clay": Region(3, 150, 3, 2, (1, 3), (1, 3), True),
    "dune": Region(3, 180, 2, 3, (1, 4), (1, 3), False),
}
DYNAMIC = ("early", "approach", "destination", "lure")
STABLE = ("place", "weather")
COUNT = 20


@dataclass(frozen=True, slots=True)
class Leg:
    sign: int
    frames: tuple
    fork: int
    bill: int
    values: tuple
    draws: tuple


class Field:
    """One real choice on every tick. The bill may be easy to predict but uncontrollable."""

    def __init__(self, area, i, mode, namespace="occasion-v1"):
        spec = self.spec = REGIONS[area]
        self.mode = mode

        def stream(key):
            label = f"{namespace}:{area}:{i}:{mode}:{key}"
            return Random(int.from_bytes(sha256(label.encode()).digest(), "big"))

        self.seed = stream("actor").getrandbits(32)
        self.index = stream("pay").randrange(5)
        self.frames = stream("map").sample([tuple(map(int, format(j, "04b"))) for j in range(16)], 16)
        self.cut = stream("cut").randint(2 * spec.encounters // 5, 3 * spec.encounters // 5)
        rng = stream("offer")
        self.affected = rng.randrange(2)
        order = rng.sample(range(spec.actions), spec.actions)
        self.routing = stream("road").sample(range(spec.actions), spec.actions)
        self.best = order[:2] if mode in DYNAMIC else order[:1] * 2
        self.target = order[2] if self.spec.actions > 2 and i % 2 else order[1 - self.affected]
        high = rng.uniform(0.57, 0.72)
        self.rates = []
        for sign in (0, 1):
            prices = [rng.uniform(0.08, 0.32) for _ in order]
            prices[self.best[sign]] = high
            if mode == "weather":
                prices = [0.10 + 0.62 * sign + 0.23 * (a == self.best[sign]) for a in range(spec.actions)]
            self.rates.append(prices)
        self.new = rng.uniform(0.90, 0.98)
        self.legs = tuple(self.schedule(stream("path"), stream("draws")))
        self.total = sum(len(z.frames) for z in self.legs[:-1])

    def schedule(self, rng, coins):
        s = self.spec
        for _ in range(s.encounters + 1):
            sign = rng.randrange(2)
            # No dedicated phase bit. Time to the next choice and bill varies.
            before = [sign] + [rng.randrange(2, 2 + s.variety) for _ in range(rng.randint(*s.approach))]
            if s.separate:
                before.insert(0, rng.randrange(2, 2 + s.variety))
            waiting = [rng.randrange(8, 8 + s.variety) for _ in range(rng.randint(*s.wait))]
            if self.mode == "destination":
                waiting = [rng.randrange(2, 2 + s.variety) for _ in waiting]
            keys = before + [7] + waiting + [None]
            bill = {"early": len(before), "approach": len(keys) - 2}.get(self.mode, len(keys) - 1)
            values = [rng.uniform(0.4, 0.6) for _ in keys]
            if self.mode == "lure":
                values[len(before)] = 0.01 + 0.98 * sign
            draws = tuple(
                tuple(coins.random() for _ in range(s.coins)) for _ in range(s.actions if s.separate else 1)
            )
            yield Leg(sign, tuple(keys), len(before), bill, tuple(values), draws)

    def see(self, label, r):
        f = self.frames[label]
        v = self.index
        return f[:v] + (r,) + f[v:]

    def life(self, changed, build=None, saved=None):
        if (build is None) == (saved is None):
            raise ValueError("Exactly one of agent or tape required")
        actor = build(5, self.spec.actions, self.index, self.seed) if build else None
        act = []
        reward = []
        direction = []
        paid = []
        expected = []
        posterior = []
        best_possible = []
        old = 0.5
        for t, leg in enumerate(self.legs[:-1]):
            frames = list(leg.frames) + [self.legs[t + 1].frames[0]]
            update = changed and t >= self.cut and leg.sign == self.affected
            for j, rate in enumerate(leg.values):
                a = actor.step(self.see(frames[j], old)) if actor else int(saved[0][len(act)])
                if a not in range(self.spec.actions):
                    raise ValueError("Invalid command")
                act.append(str(a))
                if j == leg.fork:
                    picked = a
                    direction.append(a)
                    frames[-2] = 12 + self.routing[a]
                if j == leg.bill:
                    rate = self.new if update and picked == self.target else self.rates[leg.sign][picked]
                    rolls = leg.draws[picked if self.spec.separate else 0]
                    old = fmean(z < rate for z in rolls) if rolls else rate
                    reward.append(old)
                    best_possible.append(self.new if update else max(self.rates[leg.sign]))
                else:
                    old = rate
                    best_possible.append(rate)
                if actor:
                    actor.learn(self.see(frames[j + 1], old))
                paid.append(old)
                expected.append(rate)
                if t >= self.cut:
                    posterior.append(old)
        ledger = ["".join(act), reward]
        if saved is not None and ledger != saved:
            raise ValueError("Wrong billed reward or action tape")
        return (
            ledger,
            direction,
            dict(
                earned=100 * fmean(paid),
                expected=100 * fmean(expected),
                post=100 * fmean(posterior),
                ceiling=100 * fmean(best_possible),
                bills=100 * fmean(reward),
            ),
        )

    def pair(self, build=None, saved=None):
        if (build is None) == (saved is None):
            raise ValueError("Specify one receipt source")
        first, steady, ordinary = self.life(False, build, None if saved is None else saved[0])
        c = self.cut
        times = range(c, self.spec.encounters)
        stable = 100 * fmean(steady[t] == self.best[self.legs[t].sign] for t in times)
        if self.mode in STABLE:
            if saved is not None and saved != [first]:
                raise ValueError("Extra stable ledger")
            return [first], dict(
                earned=ordinary["earned"], expected=ordinary["expected"], hold=stable, turns=self.total
            )
        second, live, shifted = self.life(True, build, None if saved is None else saved[1])
        if saved is not None and saved != [first, second]:
            raise ValueError("Extra changed ledger")
        # The same choices through the *first different paid bill*.
        until = self.total
        offset = 0
        for t, leg in enumerate(self.legs[:-1]):
            if first[1][t] != second[1][t]:
                if t < c or leg.sign != self.affected or live[t] != self.target:
                    raise ValueError("A reward changed on the wrong occasion")
                until = offset + leg.bill + 1
                break
            offset += len(leg.frames)
        if first[0][:until] != second[0][:until]:
            raise ValueError("A decision changed before feedback")
        seen = [t for t in range(c) if self.legs[t].sign == self.affected]
        chosen = [t for t in times if self.legs[t].sign == self.affected]
        other = [t for t in times if self.legs[t].sign != self.affected]
        want = self.target
        lead = self.best[self.affected]
        old = [first[1][t] for t in seen if steady[t] == lead]
        alt = [first[1][t] for t in seen if steady[t] == want]
        delay = next((j for j, t in enumerate(chosen) if live[t] == want), len(chosen))

        def proportion(actions, period, a):
            return fmean(actions[t] == a for t in period)

        def difference(period):
            return 100 * (proportion(live, period, want) - proportion(steady, period, want))

        acquired = proportion(steady, seen[-12:], lead)
        stayed = proportion(steady, chosen[-12:], lead)
        switched = proportion(live, chosen[-12:], want)
        preserved = proportion(live, other[-12:], self.best[1 - self.affected])
        full = (
            bool(old and alt)
            and fmean(old) > fmean(alt)
            and min(acquired, stayed, switched, preserved) >= 2 / 3
            and 3 * delay < len(chosen)
        )
        both = {k: (ordinary[k] + shifted[k]) / 2 for k in ordinary}
        both.update(
            stable=ordinary["earned"],
            stable_post=ordinary["post"],
            improved_post=shifted["post"],
            hold=stable,
            pre=100 * acquired,
            post_use=100 * proportion(live, chosen, want),
            other_hold=100 * proportion(live, other, self.best[1 - self.affected]),
            target_effect=difference(chosen),
            side_effect=difference(other),
            joint=100 * float(full),
            delay=delay,
            turns=2 * self.total,
        )
        return [first, second], both
