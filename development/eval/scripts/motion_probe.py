"""On which decisions should the graph controller have the last word?

From development/: python -m eval.scripts.motion_probe --example 0
"""

import csv
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from random import Random
from statistics import mean, stdev

from eval.behavior import arguments, run
from eval.scripts.signal_bridge import SCHEDULE
from eval.scripts.signal_probe import FRAMES, LENGTH, Scene, episode
from graph_agent import Agent
from research.signal_agent import SignalAgent
from research.tie_agent import MotionAgent, SecondaryPlan, SignalTieAgent

TRIPS = 96
ROUTES = len(FRAMES)


class Matched(SignalAgent):
    """The resolver alone with precisely the bridge's per-transition proposal stream."""

    def __init__(self, seed, sensors=2):
        super().__init__(sensors, seed)
        self.draws = Random(seed)

    def step(self, x):
        self.rng.seed(self.draws.getrandbits(128))
        a = super().step(x)
        if len(self.last_decision.offer.ties) != 1:
            raise AssertionError("A secondary tie would also need the primary tie-breaking stream")
        return a


@dataclass(frozen=True)
class Result:
    world: str
    tape: int
    policy: str
    earned: int
    primary: int
    opposed: int


class Monitor:
    """Tally executed primary choices and strict primary preferences voted down."""

    def __init__(self, policy, seed, sensors=2):
        self.agent = {
            "graph": lambda: Agent(sensors + 1, 2, sensors, seed),
            "ties": lambda: SignalTieAgent(sensors, seed),
            "motion": lambda: MotionAgent(sensors, seed),
            "local": lambda: MotionAgent(sensors, seed, local=True),
            "matched": lambda: Matched(seed, sensors),
            "plain": lambda: SignalAgent(sensors, seed),
            "linked": lambda: SignalAgent(sensors, seed, linked=True),
        }[policy]()
        self.primary = self.opposed = 0

    def step(self, x):
        a = self.agent.step(x)
        d = self.agent.last_decision
        plan = getattr(d, "plan", None)
        scores = d.scores
        if isinstance(plan, SecondaryPlan):
            scores += tuple(plan.primary.scores)
            self.opposed += a not in plan.primary.ties
        elif plan is not None:
            self.primary += 1
        if not all(map(isfinite, scores)):
            raise AssertionError("Non-finite acting or primary score")
        return a

    def learn(self, y):
        self.agent.learn(y)


def route(i, policy, *, layout=None, best=None, turn=False):
    # All placements of origin and two destinations. No names reach the agent.
    start, good, poor, _ = FRAMES[i if layout is None else layout]
    best = i % 2 if best is None else best
    rng = Random(783052 + i)
    observer = Monitor(policy, rng.getrandbits(64))
    x = (*start, 0.5)
    earned = 0
    for t in range(TRIPS):
        target = best ^ int(turn and t >= TRIPS // 2)
        coin = rng.random()
        a = observer.step(x)
        bonus = int(a != best and coin < 0.25)
        y = (*(good if a == target else poor), bonus)
        observer.learn(y)
        observer.step(y)
        payoff = int(a == target)
        x = (*start, payoff)
        observer.learn(x)
        earned += bonus + payoff
    return Result("route", i, policy, earned, observer.primary, observer.opposed)


def block(i):
    rows = [route(i, p) for p in ("graph", "ties", "matched", "motion")]
    if i < len(SCHEDULE):
        scene = Scene(SCHEDULE[i])
        trajectories = []
        for p in ("matched", "motion"):
            observer = Monitor(p, scene.seed)
            r, actions, rewards = episode(scene, "swap", p, agent=observer)
            rows.append(Result("swap", scene.block, p, r.earned, observer.primary, observer.opposed))
            trajectories.append((actions, rewards))
        if not observer.primary and trajectories[0] != trajectories[1]:
            raise AssertionError("Unopposed motion actor diverged from matched proposal stream")
    return rows


def display(rows):
    by_key = {(r.world, r.tape, r.policy): r for r in rows}
    keys = {("route", i, p) for i in range(ROUTES) for p in ("graph", "ties", "matched", "motion")}
    keys.update(("swap", i, p) for i in SCHEDULE for p in ("matched", "motion"))
    if set(by_key) != keys or len(rows) != len(keys):
        raise ValueError("Missing or repeated motion trial")
    for w, n, ids, policies in (
        ("route", TRIPS, range(ROUTES), ("graph", "ties", "matched", "motion")),
        ("swap", LENGTH, SCHEDULE, ("matched", "motion")),
    ):
        for p in policies:
            group = [by_key[w, i, p] for i in ids]
            delta = [(by_key[w, i, "motion"].earned - by_key[w, i, p].earned) / n for i in ids]
            print(
                f"{w:6} {p:8} {mean(r.earned for r in group) / n:.4f} reward/trip, "
                f"{sum(r.primary for r in group)}/{2 * n * len(group)} primary, "
                f"{sum(r.opposed for r in group)} strict preferences reversed; "
                f"motion minus this: {mean(delta):+.4f} +/- {stdev(delta) / len(ids) ** 0.5:.4f} paired SE"
            )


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
        run(parser, args, ROUTES, block, display, example)
