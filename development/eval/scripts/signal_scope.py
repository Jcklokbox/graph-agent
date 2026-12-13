"""What should be reconsidered when a learned response stops working?

From development/: python -m eval.scripts.signal_scope --example 0
"""

import csv
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from statistics import mean, stdev

from eval.behavior import arguments, run
from eval.scripts.signal_probe import BLOCKS, LENGTH, WINDOW, Scene, episode
from research.signal_agent import SignalAgent

WORLDS = ("one-flip", "both-flip", "swap")
POLICIES = ("retained", "shared", "frame", "path", "reopen")


@dataclass(frozen=True)
class Result:
    tape: int
    world: str
    policy: str
    earned: int
    soon_first: float
    soon_second: float
    late_right: float
    breaks: int


def block(i):
    scene = Scene(192 + i)
    rows = []
    for p in POLICIES:
        prefix = None
        for w in WORLDS:
            agent = SignalAgent(2, scene.seed, revision=None if p == "retained" else p)
            r, actions, rewards = episode(scene, w, p, agent=agent)
            if w != "swap":
                cut = 2 * scene.change
                paired = actions[: cut + 1], rewards[:cut]
                if prefix is not None and paired != prefix:
                    raise AssertionError("Future flip changed earlier behavior")
                prefix = paired
            groups = ([], [])
            for t in range(scene.change, scene.change + WINDOW):
                groups[scene.trials[t].context].append(rewards[2 * t] + rewards[2 * t + 1])
            rows.append(
                Result(
                    scene.block,
                    w,
                    p,
                    r.earned,
                    round(mean(groups[0]), 8),
                    round(mean(groups[1]), 8),
                    r.late_right,
                    len(agent.restarts),
                )
            )
    return rows


def display(rows):
    by_key = {(r.tape, r.world, r.policy): r for r in rows}
    keys = set(product(range(192, 192 + BLOCKS), WORLDS, POLICIES))
    if set(by_key) != keys or len(rows) != len(keys):
        raise ValueError("Missing or repeated scope result")
    print("Reward/trip: lifetime, first 80 after change by context, late correct purchase.")
    print("world     policy     total    ctx0    ctx1    late   path minus policy +/- paired SE")
    for w in WORLDS:
        for p in POLICIES:
            group = [by_key[192 + i, w, p] for i in range(BLOCKS)]
            delta = [(by_key[r.tape, w, "path"].earned - r.earned) / LENGTH for r in group]
            print(
                f"{w:9} {p:8} {mean(r.earned for r in group) / LENGTH:7.4f} "
                f"{mean(r.soon_first for r in group):7.4f} {mean(r.soon_second for r in group):7.4f} "
                f"{mean(r.late_right for r in group):7.4f}  {mean(delta):+.4f} +/- {stdev(delta) / BLOCKS**0.5:.4f}"
            )


def example(i):
    for r in block(i):
        print(r)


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
        run(parser, args, BLOCKS, block, display, example)
