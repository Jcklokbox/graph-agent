"""An expensive switch followed by staying, not alternation.

From development/: python -m eval.scripts.effect_trap --example 0
"""

from copy import deepcopy
from dataclasses import dataclass
from itertools import product
from random import Random
from statistics import mean
from types import SimpleNamespace

from eval.scripts.effect_local import best, one_return
from eval.scripts.quiet_probe import paired
from eval.scripts.revision_probe import main
from research.effects import Effects

N, START, LENGTH = 48, 3040000, 48
RATES = {
    "trap": ((0.60, 0.70), (0.00, 0.40)),
    "cycle": ((0.35, 0.30), (0.95, 0.45)),
    "flat": ((0.60, 0.40), (0.60, 0.40)),
}
POLICIES = ("alternate", "repeat", "cycles", "now", "next", "carry", "mean-next", "mean-carry")
PREFIXES = (0, 64)


def choose(model, p, rng):
    # When all gaps are identical, also compare the much simpler three
    # candidate cycles (repeat 0, repeat 1, alternate). No action labels.
    if p == "alternate":
        return 1 - model.previous
    plan = model.plan(None if p.startswith("mean") or p == "repeat" else rng)
    if p in ("repeat", "cycles") and plan.rows:
        (r,) = plan.rows
        a, b = r.after_zero
        c, d = r.after_one
        if p == "cycles" and (b + c) / 2 > max(a, d):
            return 1 - model.previous
        return best(rng, d - a)
    delta = plan.rates[1] - plan.rates[0]
    if p.endswith("carry"):
        delta += plan.difference
    elif p.endswith("next"):
        delta += one_return(plan)
    return best(rng, delta)


def learn(model, u, prob, coin):
    y = int(coin < prob)
    model.observe(u, y)
    model.motion.events += 3
    return y


def prefix(matrix, a, coins, cycles):
    model = Effects(SimpleNamespace(events=0))
    learn(model, 1 - a, 0.5, coins[0])
    # B -> A -> A -> B -> B covers every cell once and returns to B.
    for j in range(4 * cycles):
        u = a if j % 4 < 2 else 1 - a
        p = matrix[model.previous ^ a][u ^ a]
        learn(model, u, p, coins[1 + j])
    return model


@dataclass
class Result:
    tape: int
    world: str
    arm: int
    cycles: int
    policy: str
    first: int
    picked: int
    switched: int
    earned: int


def play(i, world, a, n, p, model, coins, seed):
    m = deepcopy(model)
    matrix = RATES[world]
    rng = Random(seed)
    picked = switched = earned = 0
    for j, coin in enumerate(coins):
        u = choose(m, p, rng)
        if not j:
            first = int(u == a)
        picked += u == a
        switched += u != m.previous
        earned += learn(m, u, matrix[m.previous ^ a][u ^ a], coin)
    return Result(i, world, a, n, p, first, picked, switched, earned)


def sample(i, start=START):
    rng = Random(start + i)
    seed = rng.getrandbits(64)
    history = [rng.random() for _ in range(1 + 4 * max(PREFIXES))]
    suffix = [rng.random() for _ in range(LENGTH)]
    return seed, history, suffix


def block(i, start=START):
    seed, history, coins = sample(i, start)
    rows = []
    for world, a, n in product(RATES, (0, 1), PREFIXES):
        model = prefix(RATES[world], a, history, n)
        rows.extend(play(i, world, a, n, p, model, coins, seed) for p in POLICIES)
    return rows


def display(rows):
    by = {(r.tape, r.world, r.arm, r.cycles, r.policy): r for r in rows}
    keys = set(product(range(N), RATES, (0, 1), PREFIXES, POLICIES))
    if set(by) != keys or len(keys) != len(rows):
        raise ValueError("Missing or repeated histories")
    print(
        "Actual return over 48 choices: trap, cycle, flat. Trap first switch, fraction A, label 0/1 reward."
    )
    for n in PREFIXES:
        print(n, "prior observations per cell")
        rewards = {}
        for p in POLICIES:
            for k in RATES:
                rewards[p, k] = [mean(by[i, k, a, n, p].earned / LENGTH for a in range(2)) for i in range(N)]
            trap = [by[i, "trap", a, n, p] for i in range(N) for a in range(2)]
            numbers = [mean(rewards[p, k]) for k in RATES]
            numbers.extend((mean(r.first for r in trap), mean(r.picked / LENGTH for r in trap)))
            numbers.extend(mean(r.earned / LENGTH for r in trap if r.arm == a) for a in range(2))
            print(f"{p:12}", *(f"{v:.4f}" for v in numbers))
        print("Trap paired differences over schedules, averaging mirrors first.")
        for a, b in (
            ("carry", "now"),
            ("carry", "next"),
            ("carry", "cycles"),
            ("carry", "repeat"),
            ("mean-carry", "mean-next"),
        ):
            print(a, "minus", b, paired([x - y for x, y in zip(rewards[a, "trap"], rewards[b, "trap"])]))


def example(i):
    seed, history, coins = sample(i)
    for a in (0, 1):
        m = prefix(RATES["trap"], a, history, max(PREFIXES))
        p = m.plan()
        print(
            f"A={a}. First choice from B. Estimated immediate, one-return difference, recurring difference:"
        )
        print(p.rates, one_return(p), p.difference)
        for policy in POLICIES:
            print(play(i, "trap", a, max(PREFIXES), policy, m, coins, seed))


if __name__ == "__main__":
    main(__doc__, N, block, display, example, Result)
