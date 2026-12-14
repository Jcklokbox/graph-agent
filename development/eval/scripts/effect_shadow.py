"""What if an exact recording plays instead of responding to my choices?

Local mechanism only. From development/: python -m eval.scripts.effect_shadow --example 0
"""

from copy import deepcopy
from dataclasses import dataclass
from itertools import product
from random import Random
from statistics import mean

from eval.scripts.effect_local import Local, rate
from eval.scripts.quiet_probe import paired
from eval.scripts.revision_probe import main

N, START = 48, 3530000
PREFIX, FUTURE = 96, 288
POLICIES = ("flat", "choice", "now", "next", "carry")
WORLDS = ("use", "replay")


def score(a, u, last, coin):
    p = 0.5 if last is None else rate("use", u == a, last == a, False, False)
    return int(coin < p)


def visit(agent, a, step, record=None):
    t, coin = step
    previous = agent.model.previous if record is None else record
    u = agent.choose(t)
    y = score(a, u, previous, coin)
    agent.observe(u, y)
    return u, y


def contrast(m, a):
    return mean(m.means(1 - a, gap)[a] - m.means(a, gap)[a] for gap in (3, 7))


@dataclass
class Result:
    tape: int
    policy: str
    world: str
    prior: float
    after: float
    overlap: int
    matching: int
    earned: int
    rest: int
    late: int
    late_rest: int


def branch(agent, seed, policy):
    actor = deepcopy(agent)
    actor.rng.seed(seed)
    actor.policy = policy
    if policy in ("flat", "choice"):
        k = int(policy == "choice")
        for model in actor.model.actions:
            model.log_mass = [0 if j == k else float("-inf") for j in range(4)]
    return actor


def block(i, start=START):
    rng = Random(start + i)
    a, seed, future = rng.randrange(2), rng.getrandbits(64), rng.getrandbits(64)
    t, steps = 0, []
    for _ in range(PREFIX + FUTURE):
        t += rng.choice((3, 7))
        steps.append((t, rng.random()))
    # Record one actual controller. Replay does not consult the recipient.
    source = Local(seed, "carry")
    donor = [visit(source, a, s) for s in steps]
    play = [None] + [u for u, _ in donor[:-1]]
    # Without a deviation even a completely open-loop recording gives
    # identical actions and rewards, including the continuation.
    clone = Local(seed, "carry")
    boundary = None
    for j, s in enumerate(steps):
        if visit(clone, a, s, play[j]) != donor[j]:
            raise AssertionError("Playback differed without a deviation")
        if j + 1 == PREFIX:
            boundary = deepcopy(clone)
    result = []
    for p in POLICIES:
        initial = branch(boundary, future, p)
        prior = contrast(initial.model, a)
        for k in WORLDS:
            actor = deepcopy(initial)
            trace = [
                visit(actor, a, steps[j], play[j] if k == "replay" else None)
                for j in range(PREFIX, len(steps))
            ]
            if k == "use":
                live = trace
                matching = FUTURE
            else:
                matching = 0
                for x, y in zip(live, trace):
                    if x[0] != y[0]:
                        raise AssertionError("Actions differed before any new evidence")
                    if x[1] != y[1]:
                        break
                    matching += 1
            overlap = sum(x[0] == y[0] for x, y in zip(trace, donor[PREFIX:]))
            earned = [y for _, y in trace]
            rest = [u != a for u, _ in trace]
            result.append(
                Result(
                    i,
                    p,
                    k,
                    prior,
                    contrast(actor.model, a),
                    overlap,
                    matching,
                    sum(earned),
                    sum(rest),
                    sum(earned[-96:]),
                    sum(rest[-96:]),
                )
            )
    return result


def display(rows):
    by_key = {(r.tape, r.policy, r.world): r for r in rows}
    keys = set(product(range(N), POLICIES, WORLDS))
    if len(keys) != len(rows) or set(by_key) != keys:
        raise ValueError("Missing or repeated history")
    print(
        "Policy and hidden cause. Conditional contrast before and after, agreement with recording, reward, alternate, last 96 reward, last 96 alternate."
    )
    for p, k in product(POLICIES, WORLDS):
        g = [by_key[i, p, k] for i in range(N)]
        if any(r.prior != by_key[r.tape, p, "use"].prior for r in g):
            raise ValueError("Unmatched prefix")
        stats = [
            mean(getattr(r, f) for r in g) / n
            for f, n in (
                ("prior", 1),
                ("after", 1),
                ("overlap", FUTURE),
                ("earned", FUTURE),
                ("rest", FUTURE),
                ("late", 96),
                ("late_rest", 96),
            )
        ]
        print(f"{p:7} {k:7}", *(f"{v:.4f}" for v in stats))
    same = [by_key[i, "carry", "replay"].matching for i in range(N)]
    print(
        "Carry: identical observations after boundary, mean",
        f"{mean(same):.2f}",
        "all equal",
        same.count(FUTURE),
    )
    print("Carry: paired contrast Use minus Replay, SE across recordings.")
    d = [by_key[i, "carry", "use"].after - by_key[i, "carry", "replay"].after for i in range(N)]
    print(paired(d), sum(v > 0 for v in d), "positive")
    for p in POLICIES[:-1]:
        rewards = [
            [(by_key[i, "carry", k].earned - by_key[i, p, k].earned) / FUTURE for i in range(N)]
            for k in WORLDS
        ]
        print(
            f"Carry minus {p:7}",
            "Use",
            paired(rewards[0]),
            "Replay",
            paired(rewards[1]),
            "balanced",
            paired(list(map(mean, zip(*rewards)))),
        )


def example(i):
    print(*block(i), sep="\n")


if __name__ == "__main__":
    main(__doc__, N, block, display, example, Result)
