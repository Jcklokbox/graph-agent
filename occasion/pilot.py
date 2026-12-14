"""Development only. Test the mechanism: the sign changes the return of the road itself."""

from dataclasses import dataclass
from hashlib import sha256
from random import Random
from statistics import fmean


@dataclass(frozen=True)
class Habitat:
    arity: int
    life: int
    grains: int
    lights: tuple
    delay: tuple
    variety: int


TERRAIN = {
    "a": Habitat(2, 112, 0, (1, 2), (1, 2), 1),
    "b": Habitat(2, 136, 3, (1, 4), (0, 2), 3),
    "c": Habitat(3, 156, 2, (1, 3), (0, 3), 2),
}


def make_plots(rng, h, mode):
    high = rng.uniform(0.59, 0.71)
    low = rng.uniform(0.12, 0.29)
    other = rng.uniform(0.17, 0.35)
    rare = rng.uniform(0.89, 0.98)
    stable = rng.sample(range(h.arity), h.arity)
    affected = rng.randrange(2)
    prices = []
    for cue in range(2):
        best = stable[0 if mode in ("place", "prognosis") else cue]
        bad = stable[1 if mode in ("place", "prognosis") else 1 - cue]
        sides = [other] * h.arity
        sides[best] = high
        sides[bad] = low
        if mode == "prognosis":
            sides = [0.10 + 0.65 * cue + 0.20 * (a == best) for a in range(h.arity)]
        prices.append((sides, best, bad))
    return affected, prices, rare


class Vineyard:
    def __init__(self, area, i, mode):
        h = self.h = TERRAIN[area]
        seed = int.from_bytes(sha256(f"practice:choice:{area}:{i}:{mode}".encode()).digest(), "big")
        rng = Random(seed)
        self.seed = rng.getrandbits(50)
        d = 4
        self.v = rng.randrange(d + 1)
        self.frames = rng.sample([tuple(map(int, format(x, "04b"))) for x in range(16)], 16)
        self.mode = mode
        self.affected, self.prices, self.rare = make_plots(rng, h, mode)
        self.cut = rng.randint(h.life // 3, h.life * 3 // 5)
        self.schedule = []
        for j in range(h.life + 1):
            cue = rng.randrange(2)
            lights = [rng.randrange(2, h.variety + 2) for _ in range(rng.randint(*h.lights))]
            delay = [rng.randrange(8, h.variety + 8) for _ in range(rng.randint(*h.delay))]
            if mode == "alias":
                delay = [rng.randrange(2, h.variety + 2) for _ in delay]
            pre = [cue] + lights
            if mode == "switch":
                pre.insert(0, rng.randrange(2, h.variety + 2))
            post = delay + [None]
            p = pre + [7] + post
            index = len(p) - 1
            if mode == "direct":
                index = len(pre)
            elif mode == "entry":
                index = len(p) - 2
            bills = [rng.uniform(0.4, 0.6) if h.variety > 1 else 0.5 for _ in p]
            wallet = [rng.random() for _ in range(h.grains)]
            if mode == "decoy":
                bills[len(pre)] = 0.01 + 0.98 * cue
            self.schedule.append((cue, p, index, bills, wallet))

    def play(self, change, build):
        h = self.h
        u = self.v
        prev = 0.5
        agent = build(5, h.arity, u, self.seed)
        paid = []
        acted = []
        for t, (cue, seq, index, bills, wallet) in enumerate(self.schedule[:-1]):
            y = seq.copy() + [self.schedule[t + 1][1][0]]
            menu, best, bad = self.prices[cue]
            for j in range(len(seq)):
                f = self.frames[y[j]]
                a = agent.step(f[:u] + (prev,) + f[u:])
                if y[j] == 7:
                    y[-2] = 12 + a
                    active = (
                        cue == self.affected and t >= self.cut and self.mode not in ("place", "prognosis")
                    )
                    price = self.rare if change and active and a == bad else menu[a]
                    acted.append((t, cue, a, best, bad))
                if j == index:
                    prev = price if not wallet else fmean(z < price for z in wallet)
                else:
                    prev = bills[j]
                f = self.frames[y[j + 1]]
                agent.learn(f[:u] + (prev,) + f[u:])
                paid.append(prev)
        return paid, acted

    def assess(self, make):
        p0, a0 = self.play(False, make)
        p1, a1 = self.play(True, make)
        pre = 100 * fmean(a == b for t, s, a, b, w in a0 if t < self.cut)
        stay = 100 * fmean(a == b for t, s, a, b, w in a0 if t >= self.cut)
        alter = 100 * fmean(a == w for t, s, a, b, w in a1 if t >= self.cut and s == self.affected)
        keep = 100 * fmean(a == b for t, s, a, b, w in a1 if t >= self.cut and s != self.affected)
        return 100 * fmean(p0 + p1), pre, stay, alter, keep, len(p0) * 2


def cheap(method):
    from functools import partial

    from occasion.agent import OccasionAgent
    from occasion.notebook import Prefix

    methods = {
        "rule": OccasionAgent,
        "ordered": Prefix,
        "bag": partial(Prefix, unordered=True),
        "unconditional": partial(OccasionAgent, condition=False),
        "separate": partial(OccasionAgent, borrow=False),
    }
    rows = []
    out = []
    for mode in ("entry", "direct", "alias", "decoy", "prognosis", "place"):
        values = [Vineyard(area, j, mode).assess(methods[method]) for area in TERRAIN for j in range(2)]
        rows.extend(values)
        parts = tuple(round(fmean(col), 2) for col in zip(*values))
        out.append(f"{method} {mode} {parts}")
    out.append(f"{method} mean {fmean(r[0] for r in rows):.3f}")
    return "\n".join(out)


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(4) as pool:
        for line in pool.map(cheap, ("rule", "ordered", "bag", "unconditional", "separate")):
            print(line, flush=True)
