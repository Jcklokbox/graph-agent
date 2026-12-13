"""Improve the predicted route, not a vote between controllers. Fresh two-action tapes."""

import csv
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from statistics import mean, stdev

from eval.behavior import arguments, run
from eval.scripts.mixed_probe import TRIPS as MIXED
from eval.scripts.mixed_probe import episode as mixed
from eval.scripts.motion_probe import TRIPS as ROUTE
from eval.scripts.motion_probe import route
from eval.scripts.signal_probe import LENGTH, Scene, episode
from research.signal_agent import SignalAgent

N = 48
LENGTHS = {"route": ROUTE, "turn": ROUTE, "mixed": MIXED, "swap": LENGTH, "appear": LENGTH}


@dataclass(frozen=True)
class Record:
    tape: int
    world: str
    policy: str
    earned: int
    route_trials: int
    route_earned: int


def block(i):
    scene = Scene(1200 + i // 4 + 24 * (i % 4))
    records = []
    for p in ("plain", "linked"):
        for w in ("route", "turn"):
            r = route(1200 + i, p, layout=i % 24, best=i // 24, turn=w == "turn")
            records.append(Record(i, w, p, r.earned, ROUTE, r.earned))
        r = mixed(1200 + i, p)
        records.append(Record(i, "mixed", p, r.earned, r.route_trials, r.route_earned))
        for w in ("swap", "appear"):
            agent = SignalAgent(2, scene.seed, linked=p == "linked")
            r, _, _ = episode(scene, w, p, agent=agent)
            records.append(Record(i, w, p, r.earned, 0, 0))
    return records


def display(rows):
    by_key = {(r.tape, r.world, r.policy): r for r in rows}
    keys = set(product(range(N), LENGTHS, ("plain", "linked")))
    if set(by_key) != keys or len(rows) != len(keys):
        raise ValueError("Missing or repeated linked trial")
    print("All rewards per trip, linked minus plain, paired SE; wins/ties over 48 tapes.")
    for w, n in LENGTHS.items():
        plain = [by_key[i, w, "plain"].earned / n for i in range(N)]
        linked = [by_key[i, w, "linked"].earned / n for i in range(N)]
        delta = [a - b for a, b in zip(linked, plain)]
        print(
            f"{w:8} {mean(linked):.4f} - {mean(plain):.4f} = "
            f"{mean(delta):+.4f} +/- {stdev(delta) / N**0.5:.4f}; "
            f"{sum(d > 0 for d in delta)} wins, {delta.count(0)} ties"
        )
        if w == "mixed":
            for p in ("plain", "linked"):
                group = [by_key[i, w, p] for i in range(N)]
                k = sum(r.route_trials for r in group)
                earned = sum(r.route_earned for r in group)
                print(
                    f"  {p:8} route {earned / k:.4f}, signal {(sum(r.earned for r in group) - earned) / (N * n - k):.4f}"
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
                    Record(**{k: Record.__annotations__[k](v) for k, v in row.items()})
                    for row in csv.DictReader(src)
                ]
            )
    else:
        run(parser, args, N, block, display, example)
