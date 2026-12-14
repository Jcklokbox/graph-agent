"""Can the agent repair a broken route without erasing its destinations' values?"""

import csv
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean, stdev

from eval.behavior import arguments, run
from eval.scripts.signal_probe import FRAMES
from research.signal_agent import SignalAgent

N, HALF = 48, 48
POLICIES = ("plain", "linked", "revise")
WORLDS = ("steady", "turn", "noise", "noisy-turn", "bonus")


@dataclass(frozen=True)
class Result:
    tape: int
    policy: str
    world: str
    earned: int
    before: int
    after: int
    prior_alarms: int
    later_alarms: int


def episode(i, policy, world, *, factory=None):
    rng = Random(485000 + i)
    start, good, poor, _ = FRAMES[i % 24]
    initial = i // 24
    seed = rng.getrandbits(64)
    actor = (
        SignalAgent(2, seed, linked=policy != "plain", revise_links=policy == "revise")
        if factory is None
        else factory(seed)
    )
    x = (*start, 0.5)
    actions, rewards, correct = [], [], []
    for t in range(2 * HALF):
        slip, coin = rng.random(), rng.random()
        target = initial ^ int(t >= HALF and world in ("turn", "noisy-turn", "bonus"))
        a = actor.step(x)
        bonus = int(world == "bonus" and a != initial and coin < 0.25)
        z = int(a == target) ^ int(world in ("noise", "noisy-turn") and slip < 0.15)
        y = (*(good if z else poor), bonus)
        actor.learn(y)
        b = actor.step(y)
        x = (*start, z)
        actor.learn(x)
        actions.extend((a, b))
        rewards.extend((bonus, z))
        correct.append(a == target)
    alarms = actor.motion.revisions if actor.motion is not None else []
    prior = sum(t <= 2 * HALF for t, *_ in alarms)
    return (
        Result(
            i,
            policy,
            world,
            sum(rewards),
            sum(correct[:HALF]),
            sum(correct[HALF:]),
            prior,
            len(alarms) - prior,
        ),
        actions,
        rewards,
    )


def block(i):
    rows = []
    for p in POLICIES:
        trials = {w: episode(i, p, w) for w in WORLDS}
        for before, after in (("steady", "turn"), ("noise", "noisy-turn")):
            _, a, r = trials[before]
            _, b, z = trials[after]
            cut = 2 * HALF
            if a[: cut + 1] != b[: cut + 1] or r[:cut] != z[:cut]:
                raise AssertionError("Future route affected an earlier action")
        rows.extend(r for r, _, _ in trials.values())
    return rows


def display(rows):
    by_key = {(r.tape, r.policy, r.world): r for r in rows}
    keys = set(product(range(N), POLICIES, WORLDS))
    if set(by_key) != keys or len(rows) != len(keys):
        raise ValueError("Missing or repeated route revision result")
    print("Reward/trip, right action before and after, tapes with alarms per half.")
    for w in WORLDS:
        for p in POLICIES:
            group = [by_key[i, p, w] for i in range(N)]
            print(
                f"{w:11} {p:7} {mean(r.earned for r in group) / (2 * HALF):.4f} "
                f"{mean(r.before for r in group) / HALF:.4f} {mean(r.after for r in group) / HALF:.4f} "
                f"{sum(r.prior_alarms > 0 for r in group)}/{N} {sum(r.later_alarms > 0 for r in group)}/{N}"
            )
        delta = [
            (by_key[i, "revise", w].earned - by_key[i, "linked", w].earned) / (2 * HALF) for i in range(N)
        ]
        print(f"  revise minus linked: {mean(delta):+.4f} +/- {stdev(delta) / N**0.5:.4f} paired SE")


def example(i):
    for row in block(i):
        print(row)


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--read", type=Path)
    args = parser.parse_args()
    if args.read:
        if args.example is not None or args.save:
            parser.error("use --read alone")
        with args.read.open(newline="") as src:
            display(
                [
                    Result(**{k: Result.__annotations__[k](v) for k, v in row.items()})
                    for row in csv.DictReader(src)
                ]
            )
    else:
        run(parser, args, N, block, display, example)
