"""Retention is not composition. Mix short and long decisions without a reset.

From development/: python -m eval.scripts.quiet_life --example 0
"""

import csv
from collections import Counter
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

from eval.behavior import arguments, run
from eval.scripts.quiet_interactions import Challenge
from eval.scripts.quiet_probe import paired
from eval.scripts.quiet_transfer import actor
from research.signal_agent import SignalAgent

N, TRIPS = 24, 720
POLICIES = ("previous", "exact", "bit", "pairs")
ROLES = ("route", "dormant", "direct", "cue")
# Unannounced changes belong to the simulator, never to the controller.
CUT = {"route": 300, "dormant": 240, "direct": 480, "cue": 560}


@dataclass(frozen=True)
class Visit:
    role: str
    origin: tuple[int, ...]
    coin: float
    target: int
    decoy: int


class Life:
    def __init__(self, i, start=892800):
        self.map = Challenge(i, start=start)
        self.seed = self.map.seed
        rng = Random(start + 2100 + i)
        other = [self.map.frame(1, *source) for source in product((0, 1), repeat=3) if any(source)]
        rng.shuffle(other)
        route, self.rich, self.poor, dormant, self.blind, direct, _ = other
        self.route_best, self.direct_best = rng.randrange(2), rng.randrange(2)
        self.visits = []
        for t in range(TRIPS + 1):
            role = rng.choice((*ROLES, "cue"))
            if role == "cue":
                c, d, e = (rng.randrange(2) for _ in range(3))
                if t >= CUT[role]:
                    d, e = 1, 1
                elif d:
                    e = 0
                x = self.map.frame(0, c, d, e)
            else:
                x = {"route": route, "dormant": dormant, "direct": direct}[role]
            self.visits.append(Visit(role, x, rng.random(), rng.randrange(2), rng.randrange(2)))


@dataclass(frozen=True)
class Segment:
    tape: int
    policy: str
    role: str
    changed: int
    visits: int
    earned: int
    selected: int
    successes: int


def episode(i, tape, policy, *, agent=None):
    a = (
        agent
        if agent is not None
        else (
            SignalAgent(4, tape.seed, linked=True, revise_links=True)
            if policy == "previous"
            else actor(tape, policy)
        )
    )
    counts, earned, selected, used = Counter(), Counter(), Counter(), Counter()
    x = (*tape.visits[0].origin, 0.5)
    for t, trial in enumerate(tape.visits[:-1]):
        role = trial.role
        changed = int(t >= CUT[role])
        key = role, changed
        counts[key] += 1
        action = a.step(x)
        nxt = tape.visits[t + 1].origin
        if role == "direct":
            right = action == (tape.direct_best ^ changed)
            reward = int(trial.coin < (0.8 if right else 0.2))
            x = (*nxt, reward)
            a.learn(x)
            selected[key] += right
            earned[key] += reward
            continue

        if role == "route":
            chosen = action == (tape.route_best ^ changed)
            y = (*(tape.rich if chosen else tape.poor), 0)
        else:
            chosen = action == tape.map.paid
            if role == "cue":
                answer = trial.target ^ tape.map.polarity("pair", trial.origin)
                place = tape.map.junction
            else:
                answer = trial.target ^ tape.map.reverse if changed else trial.decoy
                place = tape.blind
            y = (*place, answer if chosen else int(trial.coin < 0.7))
        a.learn(y)
        reply = a.step(y)
        z = int(chosen) if role == "route" else int(reply == trial.target)
        x = (*nxt, z)
        a.learn(x)
        selected[key] += chosen
        used[key] += chosen * z
        earned[key] += y[-1] + z

    if a.motion.events != 2 * TRIPS - counts["direct", 0] - counts["direct", 1]:
        raise AssertionError("One external payoff per completed action")
    return [
        Segment(i, policy, *key, counts[key], earned[key], selected[key], used[key])
        for key in product(ROLES, (0, 1))
    ]


def block(i):
    tape = Life(i)
    return [row for p in POLICIES for row in episode(i, tape, p)]


def display(rows):
    by_key = {(r.tape, r.policy, r.role, r.changed): r for r in rows}
    keys = set(product(range(N), POLICIES, ROLES, (0, 1)))
    if set(by_key) != keys or len(keys) != len(rows):
        raise ValueError("Missing or repeated life segment")
    scores = {}
    for i in range(N):
        for p in POLICIES:
            group = [by_key[i, p, r, s] for r, s in product(ROLES, (0, 1))]
            if sum(r.visits for r in group) != TRIPS:
                raise ValueError("A life must include every encounter")
            if any(r.visits != by_key[i, POLICIES[0], r.role, r.changed].visits for r in group):
                raise ValueError("Unmatched encounter opportunities")
            scores[i, p] = sum(r.earned for r in group) / TRIPS
    print(
        "Cumulative reward/encounter, then role and phase: reward, correct choice or buy rate, paid accuracy."
    )
    for p in POLICIES:
        print(f"{p:8} {mean(scores[i, p] for i in range(N)):.4f}")
        for role, changed in product(ROLES, (0, 1)):
            group = [by_key[i, p, role, changed] for i in range(N)]
            visits = sum(r.visits for r in group)
            chosen = sum(r.selected for r in group)
            use = (
                f"{sum(r.successes for r in group) / chosen:.3f}"
                if chosen and role in ("dormant", "cue")
                else "-"
            )
            print(
                f"  {role:7} {changed} {sum(r.earned for r in group) / visits:.3f} {chosen / visits:.3f} {use}"
            )
    for p in POLICIES[:-1]:
        d = [scores[i, "pairs"] - scores[i, p] for i in range(N)]
        print(f"  pairs minus {p}: {paired(d)}, {sum(x > 0 for x in d)} wins / {N}")


def example(i):
    s = Life(i)
    print("Full life with one pair-aware learner.")
    for row in episode(i, s, "pairs"):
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
                    Segment(**{k: Segment.__annotations__[k](v) for k, v in row.items()})
                    for row in csv.DictReader(src)
                ]
            )
    else:
        run(parser, args, N, block, display, example)
