"""Two different contingencies interleaved in one uninterrupted life."""

import csv
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean, stdev

from eval.behavior import arguments, run
from eval.scripts.motion_probe import Monitor

POLICIES = ("graph", "matched", "motion", "local")
BLOCKS, TRIPS = 8, 256


@dataclass(frozen=True)
class Mixed:
    tape: int
    policy: str
    earned: int
    route_trials: int
    route_earned: int
    primary_route: int
    primary_signal: int
    bought_useful: int
    bought_dummy: int
    useful_trials: int


def episode(i, policy, trips=TRIPS):
    rng = Random(400713 + i)
    frames = list(product((0, 1), repeat=3))
    rng.shuffle(frames)
    route, good, poor, useful, dummy, answer, blank, _ = frames
    starts = [rng.choice((route, route, useful, dummy)) for _ in range(trips + 1)]
    best, paid, polarity = i % 2, i // 2 % 2, i // 4 % 2
    observer = Monitor(policy, rng.getrandbits(64), sensors=3)
    total = travel = primary_route = primary_signal = useful_paid = dummy_paid = 0
    x = (*starts[0], 0.5)
    for t, origin in enumerate(starts[:-1]):
        target, noise, coin = rng.randrange(2), rng.randrange(2), rng.random()
        before = observer.primary
        a = observer.step(x)
        if origin == route:
            primary_route += observer.primary - before
            r = int(a != best and coin < 0.25)
            arrival = good if a == best else poor
        else:
            primary_signal += observer.primary - before
            useful_paid += a == paid and origin == useful
            dummy_paid += a == paid and origin == dummy
            clue = (target ^ polarity) if origin == useful else noise
            r = clue if a == paid else int(coin < 0.7)
            arrival = answer if origin == useful else blank
        y = (*arrival, r)
        observer.learn(y)
        b = observer.step(y)
        z = int(a == best) if origin == route else int(b == target)
        x = (*starts[t + 1], z)
        observer.learn(x)
        total += r + z
        travel += (r + z) * (origin == route)
    return Mixed(
        i,
        policy,
        total,
        starts[:-1].count(route),
        travel,
        primary_route,
        primary_signal,
        useful_paid,
        dummy_paid,
        starts[:-1].count(useful),
    )


def block(i):
    return [episode(i, p) for p in POLICIES]


def display(rows):
    indexed = {(r.tape, r.policy): r for r in rows}
    keys = set(product(range(BLOCKS), POLICIES))
    if set(indexed) != keys or len(rows) != len(keys):
        raise ValueError("Missing or repeated mixed run")
    print(
        "Reward/trip overall, route, signal; primary first actions by domain; local minus rival, paired SE."
    )
    for p in POLICIES:
        group = [indexed[i, p] for i in range(BLOCKS)]
        n = sum(r.route_trials for r in group)
        m = BLOCKS * TRIPS - n
        delta = [(indexed[r.tape, "local"].earned - r.earned) / TRIPS for r in group]
        print(
            f"{p:8} {mean(r.earned for r in group) / TRIPS:.4f} "
            f"{sum(r.route_earned for r in group) / n:.4f} {sum(r.earned - r.route_earned for r in group) / m:.4f} "
            f"{sum(r.primary_route for r in group)}/{n} {sum(r.primary_signal for r in group)}/{m} "
            f"{mean(delta):+.4f} +/- {stdev(delta) / BLOCKS**0.5:.4f}"
        )


def example(i):
    for p in POLICIES:
        print(episode(i, p, 64), flush=True)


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
                    Mixed(**{k: Mixed.__annotations__[k](v) for k, v in row.items()})
                    for row in csv.DictReader(src)
                ]
            )
    else:
        run(parser, args, BLOCKS, block, display, example)
