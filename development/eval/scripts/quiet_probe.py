"""An unseen improvement and its identical control. All attempts have a cost.

From development/: python -m eval.scripts.quiet_probe --example 0
"""

import csv
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from statistics import mean, stdev

from eval.behavior import arguments, run
from eval.scripts.signal_probe import LENGTH, WINDOW, Scene, episode
from research.response_agent import ResponseAgent
from research.signal_agent import SignalAgent

N = 48
POLICIES = ("previous", "fixed", "seen", "mean", "cells", "fast", "revisit")
WORLDS = ("absent", "appear")


@dataclass(frozen=True)
class Independent:
    mean: tuple[float, ...]
    rates: tuple[float, ...]

    def explain(self):
        return "Independent discounted beta counts"


class Cells:
    """Same four inputs, same planner, no list of maps. Discount by local visits."""

    def __init__(self):
        # Each cell: last update, fractional wins and fractional losses.
        self.cells = [(0, 0.0, 0.0)] * 4

    def _counts(self, visit, hazard, index):
        stamp, won, lost = self.cells[index]
        keep = (1 - hazard) ** (visit - stamp)
        return won * keep, lost * keep

    def observe(self, visit, hazard, dormant, signal, action, won):
        if signal is not None:
            i = 2 * signal + action
            a, b = self._counts(visit, hazard, i)
            self.cells[i] = visit, a + won, b + (1 - won)

    def forecast(self, visit, hazard, dormant, rng=None):
        counts = [self._counts(visit, hazard, i) for i in range(4)]
        means = tuple((w + 0.5) / (w + l + 1) for w, l in counts)
        rates = means if rng is None else tuple(rng.betavariate(w + 0.5, l + 0.5) for w, l in counts)
        return Independent(means, rates)


class CellAgent(ResponseAgent):
    memory = Cells


def actor(sensors, seed, policy):
    if policy == "previous":
        return SignalAgent(sensors, seed, linked=True, revise_links=True)
    if policy in ("cells", "fast"):
        return CellAgent(sensors, seed, hazard=0.005 if policy == "cells" else 0.05)
    settings = {
        "fixed": {"hazard": 0.0},
        "seen": {"dormant": False},
        "mean": {"sample": False},
        "revisit": {},
    }
    return ResponseAgent(sensors, seed, **settings[policy])


def scene_for(i, start=720000):
    # The first half covers all 24 layouts; each layout appears again
    # with both action and polarity inverted.
    return Scene(start + i % 24 + 24 * ((i // 24) ^ (i % 2)) + 48 * ((i // 24) ^ (i // 2 % 2)))


def check_silence(scene, absent, appear):
    """Same observations => identical actions, *past* the change if the offer is ignored."""
    _, a, r = absent
    _, b, s = appear
    end = len(r)
    for t in range(scene.change, LENGTH):
        trial = scene.trials[t]
        if trial.context == 1 and a[2 * t] == scene.paid and trial.dummy != (trial.target ^ scene.reverse):
            end = 2 * t
            break
    if a[: end + 1] != b[: end + 1] or r[:end] != s[:end] or (end < len(r) and r[end] == s[end]):
        raise AssertionError("Behavior diverged without new information")


@dataclass(frozen=True)
class Result:
    tape: int
    policy: str
    world: str
    earned: int
    purchases: int
    early: int
    later: int
    uses: int
    possible: int
    late: int
    late_possible: int
    blind: float


def summarize(i, scene, trial):
    row, actions, rewards = trial
    available = [t for t in range(scene.change, LENGTH) if scene.trials[t].context]
    chosen = [t for t in available if actions[2 * t] == scene.paid]
    return Result(
        i,
        row.policy,
        row.world,
        row.earned,
        row.purchases,
        actions[: 2 * scene.change : 2].count(scene.paid),
        len(chosen),
        sum(rewards[2 * t + 1] for t in chosen),
        len(available),
        sum(t >= LENGTH - WINDOW for t in chosen),
        sum(t >= LENGTH - WINDOW for t in available),
        row.matched,
    )


def pair(i, scene, policy):
    trials = [episode(scene, w, policy, agent=actor(2, scene.seed, policy)) for w in WORLDS]
    check_silence(scene, *trials)
    return [summarize(i, scene, t) for t in trials]


def block(i):
    scene = scene_for(i)
    return [t for p in POLICIES for t in pair(i, scene, p)]


def paired(values):
    return f"{mean(values):+.4f} +/- {stdev(values) / len(values) ** 0.5:.4f}"


def display(rows):
    by_key = {(r.tape, r.policy, r.world): r for r in rows}
    keys = set(product(range(N), POLICIES, WORLDS))
    if set(by_key) != keys or len(rows) != len(keys):
        raise ValueError("Missing or repeated quiet trial")
    print(
        "Reward/trip, blind EV; all buys per tape; changed context: buy rate, use, late buys, tapes never back."
    )
    for w in WORLDS:
        for p in POLICIES:
            group = [by_key[i, p, w] for i in range(N)]
            buy = sum(r.later for r in group)
            useful = f"{sum(r.uses for r in group) / buy:.3f}" if buy else "  -  "
            print(
                f"{w:7} {p:8} {mean(r.earned for r in group) / LENGTH:.4f} "
                f"{mean(r.blind for r in group) / LENGTH:.4f} {mean(r.purchases for r in group):6.1f} "
                f"{buy / sum(r.possible for r in group):.3f} {useful} "
                f"{sum(r.late for r in group) / sum(r.late_possible for r in group):.3f} "
                f"{sum(not r.later for r in group)}/{N}"
            )
    print("Paired cumulative reward/trip: revisit minus rival (mean +/- one paired SE).")
    for p in POLICIES[:-1]:
        diff = [
            [(by_key[i, "revisit", w].earned - by_key[i, p, w].earned) / LENGTH for i in range(N)]
            for w in WORLDS
        ]
        both = [mean(values) for values in zip(*diff)]
        print(f"{p:8} absent {paired(diff[0])}, appear {paired(diff[1])}, balanced {paired(both)}")


def example(i):
    scene = scene_for(i)
    print("Fields later through late_possible refer to the location where a hidden change is possible.")
    for p in POLICIES:
        for row in pair(i, scene, p):
            print(row)


def read(path):
    with path.open(newline="") as src:
        return [
            Result(**{k: Result.__annotations__[k](v) for k, v in row.items()}) for row in csv.DictReader(src)
        ]


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--read", type=Path)
    args = parser.parse_args()
    if args.read:
        if args.example is not None or args.save:
            parser.error("use --read alone")
        display(read(args.read))
    else:
        run(parser, args, N, block, display, example)
