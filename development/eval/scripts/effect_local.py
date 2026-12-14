"""Does paying a cost now change the next local opportunity?

Local components only. From development/: python -m eval.scripts.effect_local --example 0
"""

from dataclasses import dataclass
from itertools import product
from random import Random
from statistics import mean
from types import SimpleNamespace

from eval.scripts.quiet_probe import paired
from eval.scripts.revision_probe import main
from research.effects import Effects, bucket
from research.signal_agent import Table

N, START, LENGTH = 32, 2820000, 192
WORLDS = ("use", "gap", "yoked", "warm", "both", "cost")
POLICIES = ("habit", "timer", "choice", "joint", "now", "next", "carry")


def rate(world, take, taken, long, donor):
    # The first visit is handled separately by the evaluator.
    if world == "cost":
        return (0.35 if taken else 0.95) if take else (0.30 if taken else 0.45)
    if world not in WORLDS:
        raise ValueError(world)
    if not take:
        return 0.25
    high = {"use": not taken, "gap": long, "yoked": not donor, "warm": taken, "both": taken != long}
    return 0.95 if high[world] else 0.45


def one_return(plan):
    visits = sum(r.count for r in plan.rows)
    if not visits:
        return 0.0
    return sum(r.count * (max(r.after_one) - max(r.after_zero)) for r in plan.rows) / visits


def best(rng, delta):
    return int(delta > 0) if abs(delta) > 1e-10 else rng.randrange(2)


class Local:
    """One local model. Use the same draw before changing how far to look."""

    def __init__(self, seed, policy):
        self.rng, self.policy = Random(seed), policy
        self.time = SimpleNamespace(events=0)
        self.model = Effects(self.time)
        if policy in ("choice", "joint"):
            k = 1 if policy == "choice" else 3
            for action in self.model.actions:
                action.log_mass = [0 if j == k else float("-inf") for j in range(4)]

    def choose(self, at):
        self.time.events = at
        plan = self.model.plan(self.rng)
        if self.policy == "now":
            d = 0.0
        elif self.policy == "next":
            d = one_return(plan)
        else:
            d = plan.difference
        before = plan.rates[1] - plan.rates[0]
        u = best(self.rng, before + d)
        self.flipped = (1 - 2 * u) * before > 1e-10 and abs(before + d) > 1e-10
        return u

    def observe(self, u, won):
        self.model.observe(u, won)


class Recent:
    """Immediate Thompson rules: time since use or previous action and reward."""

    flipped = False

    def __init__(self, seed, policy):
        self.rng, self.policy = Random(seed), policy
        self.tables = {}
        self.last = [None, None]
        self.event = None

    def choose(self, at):
        self.at = at
        self.cells = []
        for a, t in enumerate(self.last):
            k = (None if t is None else bucket(at - t)) if self.policy == "timer" else self.event
            self.cells.append(self.tables.setdefault((k, a), Table()))
        left, right = [cell.sample(self.rng) for cell in self.cells]
        return best(self.rng, right - left)

    def observe(self, u, won):
        self.cells[u].observe(won)
        self.last[u] = self.at
        self.event = (u, won)


def donor_tape(seed, target, times):
    # Another actual acting local learner, same visit times but
    # independent choices and coins. The recipient cannot change it.
    rng = Random(seed)
    agent = Local(rng.getrandbits(64), "carry")
    used = True
    result = []
    for j, t in enumerate(times):
        result.append(used)
        u = agent.choose(t)
        p = rate("use", u == target, used, False, False) if j else 0.5
        agent.observe(u, int(rng.random() < p))
        used = u == target
    return tuple(result)


class Tape:
    def __init__(self, i, start=START):
        rng = Random(start + i)
        self.seed = rng.getrandbits(64)
        self.target = rng.randrange(2)
        self.times = [0]
        while len(self.times) < LENGTH:
            self.times.append(self.times[-1] + rng.choice((3, 7)))
        self.coins = [rng.random() for _ in self.times]
        self.donor = donor_tape(rng.getrandbits(64), self.target, self.times)


@dataclass
class Result:
    tape: int
    policy: str
    world: str
    n: int = 0
    earned: int = 0
    expected: float = 0.0
    rested: int = 0
    changes: int = 0
    flipped: int = 0
    after_use: int = 0
    left: int = 0

    def ticket(self, take, last, long, donor, coin, flipped):
        p = 0.5 if last is None else rate(self.world, take, last, long, donor)
        y = int(coin < p)
        self.n += 1
        self.earned += y
        self.expected += p
        self.rested += not take
        self.changes += last is not None and last != take
        self.flipped += flipped
        self.after_use += last is True
        self.left += last is True and not take
        return y


def run(i, tape, policy, world):
    cls = Recent if policy in ("timer", "habit") else Local
    agent = cls(tape.seed, policy)
    r = Result(i, policy, world)
    last = None
    for j, t in enumerate(tape.times):
        u = agent.choose(t)
        take = u == tape.target
        y = r.ticket(
            take, last, j > 0 and t - tape.times[j - 1] >= 4, tape.donor[j], tape.coins[j], agent.flipped
        )
        agent.observe(u, y)
        last = take
    return r


def block(i, start=START):
    tape = Tape(i, start)
    return [run(i, tape, p, k) for k in WORLDS for p in POLICIES]


def display(rows):
    by_key = {(r.tape, r.policy, r.world): r for r in rows}
    keys = set(product(range(N), POLICIES, WORLDS))
    if set(by_key) != keys or len(keys) != len(rows) or any(r.n != LENGTH for r in rows):
        raise ValueError("Missing or repeated histories")
    print("Actual reward per visit. Equal-weight worlds last.")
    for p in POLICIES:
        rates = [mean(by_key[i, p, k].earned / LENGTH for i in range(N)) for k in WORLDS]
        print(f"{p:9}", *(f"{v:.4f}" for v in rates + [mean(rates)]))
    print("Carry minus control; paired reward per action (SE over schedules).")
    for p in POLICIES[:-1]:
        diffs = [
            [(by_key[i, "carry", k].earned - by_key[i, p, k].earned) / LENGTH for k in WORLDS]
            for i in range(N)
        ]
        print(
            f"{p:9} all {paired(list(map(mean, diffs)))}, use {paired([v[0] for v in diffs])}, "
            f"yoked {paired([v[2] for v in diffs])}, cost {paired([v[-1] for v in diffs])}"
        )
    print("World. Carry expected reward; alternative, switch, strict flip fractions. Now alternative share.")
    for k in WORLDS:
        cols = [
            mean(getattr(by_key[i, "carry", k], f) / LENGTH for i in range(N))
            for f in ("expected", "rested", "changes", "flipped")
        ]
        cols.append(mean(by_key[i, "now", k].rested / LENGTH for i in range(N)))
        print(f"{k:9}", *(f"{v:.4f}" for v in cols))


def example(i):
    tape = Tape(i)
    for k in WORLDS:
        print(run(i, tape, "carry", k))


if __name__ == "__main__":
    main(__doc__, N, block, display, example, Result)
