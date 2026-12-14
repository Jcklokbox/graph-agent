"""Multiple kinds of causality in the same life; no marked phases for the learner."""

from hashlib import sha256
from random import Random
from statistics import fmean

from journey.roads import District, Terrain

CASH = ("noise", "sign", "price")
TRAVEL = ("scramble", "ferry", "rotor")
INTERLEAVED = ("road", "shop", "both")
GROUPS = {"cash": CASH, "travel": TRAVEL, "interleaved": INTERLEAVED}
REGIONS = {
    "west": Terrain(2, 288, (3, 6), (1, 3), (0, 2), 1, False),
    "south": Terrain(3, 336, (4, 7), (0, 3), (0, 2), 2, True),
    "north": Terrain(4, 408, (3, 7), (1, 3), (0, 2), 3, False),
}
COUNT = 32


def paid(before, after, values, cut):
    return {
        "earned": 100 * fmean(before + after),
        "stable": 100 * fmean(before),
        "post_stable": 100 * fmean(before[cut:]),
        "post_changed": 100 * fmean(after[cut:]),
        "expected": 100 * fmean(values),
    }


class Town:
    """Only the immediately available binary readings and actual payoff are supplied.

    A street sells one delayed service. An unrelated counter also takes
    orders, sometimes during the walk, sometimes after the destination.
    They have independent mappings, rewards and change interventions.
    """

    def __init__(self, region, i, scene, terrain=None):
        self.spec = tr = REGIONS[region] if terrain is None else terrain
        self.mode = scene
        self.base = District(f"linked-v1:{region}:{scene}", tr, i, "visit")

        def rng(tag):
            key = f"linked-town:1:{region}:{i}:{scene}:{tag}"
            return Random(int.from_bytes(sha256(key.encode()).digest(), "big"))

        self.menu = rng("map").sample(range(tr.k), tr.k)
        self.signs = rng("bit").sample(range(3), 2)
        cost = rng("shop")
        high = cost.uniform(0.56, 0.70)
        self.shop = [high, cost.uniform(0.10, 0.34)] + [
            cost.uniform(0.08, high - 0.14) for _ in range(tr.k - 2)
        ]
        self.bump = cost.uniform(0.91, 0.985)
        times = rng("steps")
        if scene in CASH:
            self.jobs = [("shop", times.randrange(8)) for _ in range(tr.horizon + 1)]
        elif scene == "street":
            self.jobs = []
            while len(self.jobs) <= tr.horizon:
                self.jobs.append(("road", 4))
                self.jobs.extend([("wait", 6)] * times.randint(*tr.before))
                stalls = [("shop", times.choice((5, 7))) for _ in range(times.randint(1, 3))]
                stalls.insert(times.randrange(len(stalls) + 1), ("settle", None))
                self.jobs.extend(stalls)
        else:
            raise ValueError("Unknown town")

    def order(self, f, a):
        bits = self.base.frames[f]
        if self.mode == "street":
            sign = f == 7
        else:
            i, j = self.signs
            sign = bits[i] ^ bits[j]
        # For "price" the contrast is a price, not a new mapping.
        target = self.menu[a]
        if self.mode in ("street", "sign") and sign and target < 2:
            target = 1 - target
        extra = self.base.charge if self.mode == "price" and sign and target == 0 else 0.0
        return target, extra

    def life(self, change, make=None, saved=None):
        game = self.base
        h, k = self.spec.horizon, self.spec.k
        if (make is None) == (saved is None) or (saved is not None and len(saved) != 2 * h):
            raise ValueError("One source of paid actions required")
        actor = make(4, k, game.position, game.seed) if make is not None else None
        direction = launch = 0
        labels, fees, values = [], [], []
        chosen = {"shop": [], "road": []}
        outcome = 0.5
        for t, draw in enumerate(game.draws):
            kind, f = self.jobs[t]
            x = game.reading(direction if f is None else f, outcome)
            if actor is not None:
                if t:
                    actor.learn(x)
                a = actor.step(x)
            else:
                a = int(saved[t])
            if a not in range(k):
                raise ValueError("Bad command")
            rate = 0.5
            if kind == "road":
                direction = game.routing[f][a]
                launch = t
                if t >= game.cut:
                    chosen["road"].append(direction == 1)
            elif kind == "settle":
                better = change in ("road", "both") and launch >= game.cut and direction == 1
                rate = game.high if better else game.rates[direction]
            elif kind == "shop":
                result, extra = self.order(f, a)
                if t >= game.cut:
                    chosen["shop"].append(result == 1)
                better = change in ("shop", "both") and t >= game.cut and result == 1
                rate = self.bump if better else self.shop[result] + extra
            z = sum(u < rate for u in draw[0 if self.spec.common else a])
            outcome = z / self.spec.units
            values.append(rate)
            labels.append(str(a))
            fees.append(str(z))
        if actor is not None:
            last = self.jobs[h][1]
            actor.learn(game.reading(direction if last is None else last, outcome))
        tape = "".join(labels + fees)
        if saved is not None and tape != saved:
            raise ValueError("Wrong town receipt")
        return tape, [int(z) / self.spec.units for z in fees], values, chosen

    def cases(self, make=None, saved=None):
        variants = ("steady", *INTERLEAVED) if self.mode == "street" else ("steady", "shop")
        if (make is None) == (saved is None) or saved is not None and set(saved) != set(variants):
            raise ValueError("Incomplete interventions")
        tapes = {}
        rows = {}
        h = self.spec.horizon
        for name in variants:
            tape, money, values, chosen = self.life(name, make, None if saved is None else saved[name])
            tapes[name] = tape
            if name == "steady":
                u, price, old = money, values, chosen
                continue
            for t in range(h):
                if tapes["steady"][t] != tape[t]:
                    raise ValueError("First different choice precedes any observed change")
                if tapes["steady"][t + h] != tape[t + h]:
                    break
            row = paid(u, money, price + values, self.base.cut)
            if self.mode == "street":
                row.update({k: 100 * (fmean(chosen[k]) - fmean(old[k])) for k in old})
            rows[name if self.mode == "street" else self.mode] = row
        return tapes, rows


def exercise(region, i, make=None, saved=None):
    if (make is None) == (saved is None):
        raise ValueError("Supply a policy or its records")
    tapes, rows = {}, {}
    for scene in CASH + ("street",):
        game = Town(region, i, scene)
        tapes[scene], group = game.cases(make, None if saved is None else saved[scene])
        rows.update(group)
    for scene in TRAVEL:
        game = District("linked-v1:" + region, REGIONS[region], i, scene)
        tapes[scene], rows[scene] = game.pair(make, None if saved is None else saved[scene])
    if saved is not None and tapes != saved:
        raise ValueError("Unexpected receipts")
    return tapes, rows
