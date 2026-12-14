"""Spend the interval remembering one thing while doing another.

From development/: python -m eval.scripts.revision_stress --example 0
"""

from dataclasses import dataclass
from itertools import product
from random import Random
from statistics import mean

from eval.scripts.quiet_probe import paired
from eval.scripts.revision_blind import TRIALS, Informed, Tape
from eval.scripts.revision_probe import Direct, actor, main
from research.event_agent import EventAgent

N = 16
POLICIES = ("paths", "revise", "informed", "null", "share")


@dataclass(frozen=True)
class Result:
    tape: int
    policy: str
    steps: int
    reward: int
    direct: int
    before: int
    after: int
    first: int
    delayed: int
    early: int
    late: int


def trial(i, tape, p, *, factory=actor):
    rng = Random(tape.seed + 281)
    change = rng.randint(136, 184)
    incumbent = rng.randrange(2)
    if p == "informed":
        # These two simple memories are told when to act, which bit was
        # flashed and that the intervening choices need no context.
        cue = Informed(tape.seed)
        direct = Direct(tape.seed, False)
        agent = None
    elif p in ("share", "null"):
        agent = EventAgent(3, tape.seed, share=True)
    else:
        agent = factory(3, tape.seed, p)
    x = (*tape.rounds[0].frames[0], 0.5)
    before = []
    after = []
    delayed = []
    count = earned = early = late = 0
    for t, r in enumerate(tape.rounds[:-1]):
        for j, frame in enumerate(r.frames):
            if x[:-1] != frame:
                raise AssertionError("Mismatched observation")
            choice = j == len(r.frames) - 1
            if agent is not None:
                u = agent.step(x)
            elif choice:
                u = cue.choose(r.cue)
            else:
                u = 0 if j == 0 else direct.step((0, x[-1]))
            if choice:
                target = r.unrelated if p == "null" else r.target
                hit = u == target
                delayed.append(hit)
                early += hit * any(c <= t < c + 24 for c in tape.cuts)
                late += hit * any(c - 32 <= t < c for c in (*tape.cuts, TRIALS))
                prob = 0.85 if hit else 0.15
            elif j == 0:
                prob = 0.5
            else:
                changed = t >= change
                hit = u == (incumbent ^ changed)
                (after if changed else before).append(hit)
                prob = 0.8 if hit else 0.2
            y = int(r.coins[j] < prob)
            count += 1
            earned += y
            nxt = tape.rounds[t + 1].frames[0] if choice else r.frames[j + 1]
            x = (*nxt, y)
            if agent is not None:
                agent.learn(x)
            elif choice:
                cue.update(r.cue, u, y)
            elif j > 0:
                direct.learn((0, y))
    if agent is not None and agent.motion.events != count:
        raise AssertionError("Each step must have one observed consequence")
    return Result(
        i,
        p,
        count,
        earned,
        len(before) + len(after),
        sum(before),
        sum(after),
        sum(after[:48]),
        sum(delayed),
        early,
        late,
    )


def block(i):
    tape = Tape(i, start=1680000)
    return [trial(i, tape, p) for p in POLICIES]


def summary(rows, policies, target):
    by_key = {(r.tape, r.policy): r for r in rows}
    keys = set(product(range(N), policies))
    if len(rows) != len(keys) or set(by_key) != keys:
        raise ValueError("Missing or repeated life")
    print("Reward/step. Then correct: direct overall, first 48 after reversal; delayed overall, early, late.")
    for p in policies:
        group = [by_key[i, p] for i in range(N)]
        if any(r.steps != r.direct + 2 * TRIALS or r.steps != by_key[r.tape, target].steps for r in group):
            raise ValueError("Unmatched opportunity counts")
        scores = [
            mean(r.reward / r.steps for r in group),
            mean((r.before + r.after) / r.direct for r in group),
        ]
        scores.extend(
            mean(getattr(r, k) for r in group) / length
            for k, length in [("first", 48), ("delayed", TRIALS), ("early", 48), ("late", 96)]
        )
        print(f"{p:10}", *(f"{v:.4f}" for v in scores))
        if p not in ("null", target):
            d = [(by_key[r.tape, target].reward - r.reward) / r.steps for r in group]
            print(
                f"  total {target} - {p}: {paired(d)}, {sum(x > 0 for x in d)} wins / {sum(x == 0 for x in d)} ties"
            )


def display(rows):
    summary(rows, POLICIES, "share")


def example(i):
    print(trial(i, Tape(i, start=1680000), "share"))


if __name__ == "__main__":
    main(__doc__, N, block, display, example, Result)
