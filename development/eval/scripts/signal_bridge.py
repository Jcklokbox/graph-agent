"""Does giving SignalAgent only exact Agent ties still work? Fresh tapes, swap only."""

import csv
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from statistics import mean, stdev

from eval.behavior import arguments, run
from eval.scripts.signal_probe import LENGTH, Scene, episode
from graph_agent import Agent
from research.tie_agent import SignalTieAgent

SCHEDULE = tuple(96 + 24 * (i % 4) + (7 * i) % 24 for i in range(8))
POLICIES = ("agent", "retained", "commit", "shared")


@dataclass(frozen=True)
class Result:
    tape: int
    policy: str
    earned: int
    early_right: float
    late_right: float
    late_breaks: int
    primary_ties: int


class Count:
    """Observe primary ties after the real step; never choose or replace an action."""

    def __init__(self, agent):
        self.agent = agent
        self.ties = 0

    @property
    def signal(self):
        return getattr(self.agent, "signal", None)

    def step(self, x):
        action = self.agent.step(x)
        plan = self.agent.last_decision.plan
        self.ties += len(getattr(plan, "primary", plan).ties) == 2
        return action

    def learn(self, y):
        self.agent.learn(y)


def block(i):
    scene = Scene(SCHEDULE[i])
    settings = {"retained": {"revision": None}, "commit": {"anticipate": False}, "shared": {}}
    for p in POLICIES:
        agent = Agent(3, 2, 2, scene.seed) if p == "agent" else SignalTieAgent(2, scene.seed, **settings[p])
        observer = Count(agent)
        result, _, _ = episode(scene, "swap", p, agent=observer)
        yield Result(
            scene.block,
            p,
            result.earned,
            result.early_right,
            result.late_right,
            result.later_breaks,
            observer.ties,
        )


def records(i):
    return list(block(i))


def display(rows):
    by_key = {(r.tape, r.policy): r for r in rows}
    keys = set(product(SCHEDULE, POLICIES))
    if set(by_key) != keys or len(rows) != len(keys):
        raise ValueError("Missing or repeated signal bridge result")
    print(f"{len(SCHEDULE)} fresh tapes, {LENGTH} trips each; shared minus rival, paired SE.")
    for p in POLICIES:
        group = [by_key[i, p] for i in SCHEDULE]
        differences = [(by_key[i, "shared"].earned - by_key[i, p].earned) / LENGTH for i in SCHEDULE]
        print(
            f"{p:8} {mean(r.earned for r in group) / LENGTH:.4f} reward/trip, "
            f"{mean(r.late_right for r in group):.3f} late correct, "
            f"{sum(r.primary_ties for r in group)}/{2 * LENGTH * len(group)} ties; "
            f"delta {mean(differences):+.4f} +/- {stdev(differences) / len(group) ** 0.5:.4f}"
        )


def example(i):
    for row in block(i):
        print(row, flush=True)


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
        run(parser, args, len(SCHEDULE), records, display, example)
