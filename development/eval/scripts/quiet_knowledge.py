"""What can be read from two different learners after exactly the same experience?

These are diagnostic off-policy readouts, not returns from a new actor.
From development/: python -m eval.scripts.quiet_knowledge --example 0
"""

import csv
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from statistics import mean

from eval.behavior import arguments, run
from eval.scripts.quiet_probe import WORLDS, N, actor, scene_for, summarize
from eval.scripts.quiet_probe import read as read_choices
from eval.scripts.signal_probe import LENGTH, episode
from research.signal_agent import SignalAgent, values

COLLECTORS = ("previous", "revisit")
READERS = (*COLLECTORS, "cells")
STAGES = ("prior", "early", "end")


def rates(learner, place, action):
    """Four predictions from the memory without changing it."""
    if isinstance(learner, SignalAgent):
        return tuple(learner._predict(place, (action, s), b) for s, b in product((0, 1), repeat=2))
    return learner._forecast(place, action).mean


def measure(q, polarity, informative):
    """No response policy gets these counterfactuals or target probabilities."""
    targets = [float((s ^ polarity) == b) if informative else 0.5 for s, b in product((0, 1), repeat=2)]
    error = mean((v - p) ** 2 for v, p in zip(q, targets))
    correct = 0.0
    for s in (0, 1):
        right = s ^ polarity
        diff = q[2 * s + right] - q[2 * s + 1 - right]
        correct += 0.25 if abs(diff) < 1e-10 else 0.5 * int(diff > 0)
    before, after = values(0.5, q[:2], q[2:])
    return error, (correct if informative else 0.5), after - before


@dataclass(frozen=True)
class Readout:
    tape: int
    collector: str
    world: str
    reader: str
    stage: str
    dormant: int
    observed: int
    error: float
    decoder: float
    value: float


def replay(i, scene, collector, world, reference=None):
    source = actor(2, scene.seed, collector)
    actual = episode(scene, world, collector, agent=source)
    if reference is not None and summarize(i, scene, actual) != reference:
        raise AssertionError("This is not the measured collection policy")
    _, actions, rewards = actual
    seen = [t for t in range(scene.change) if scene.trials[t].context]
    paid = scene.paid
    dormant = int(
        any(actions[2 * t] == paid for t in seen[:-8]) and all(actions[2 * t] != paid for t in seen[-8:])
    )
    learners = {name: actor(2, scene.seed, name) for name in READERS}
    cut = {scene.change: "prior", scene.change + 80: "early", LENGTH: "end"}
    rows = []
    observed = 0
    for t, trial in enumerate(scene.trials[:-1]):
        first, second = actions[2 * t : 2 * t + 2]
        r, z = rewards[2 * t : 2 * t + 2]
        x = scene.frames[trial.context]
        y = scene.frames[trial.context + 2]
        nxt = scene.frames[scene.trials[t + 1].context]
        observed += int(t >= scene.change and trial.context == 1 and first == paid)
        for name, learner in learners.items():
            learner._record(x, first, r, y)
            learner._record(y, second, z, nxt)
            if t + 1 in cut:
                q = rates(learner, scene.frames[3], paid)
                metrics = measure(q, scene.reverse, world == "appear" and t + 1 > scene.change)
                rows.append(Readout(i, collector, world, name, cut[t + 1], dormant, observed, *metrics))
    if rates(source, scene.frames[3], paid) != rates(learners[collector], scene.frames[3], paid):
        raise AssertionError("Replayed collector differs from the original")
    return rows


def block(i):
    path = Path(__file__).resolve().parents[2] / "results/quiet/quiet.csv"
    saved = {(r.policy, r.world): r for r in read_choices(path) if r.tape == i}
    scene = scene_for(i)
    return [r for p in COLLECTORS for w in WORLDS for r in replay(i, scene, p, w, saved[p, w])]


def display(rows):
    by_key = {(r.tape, r.collector, r.world, r.reader, r.stage): r for r in rows}
    keys = set(product(range(N), COLLECTORS, WORLDS, READERS, STAGES))
    if set(by_key) != keys or len(keys) != len(rows):
        raise ValueError("Missing or repeated readout")
    print("Collector -> reader; purchases, mean squared probability error, frozen accuracy, answer value.")
    for p in COLLECTORS:
        for reader in READERS:
            for w, s in (("absent", "end"), ("appear", "early"), ("appear", "end")):
                group = [by_key[i, p, w, reader, s] for i in range(N)]
                print(
                    f"{p:8} -> {reader:8} {w:7} {s:5} {mean(r.observed for r in group):6.1f} "
                    f"{mean(r.error for r in group):.4f} {mean(r.decoder for r in group):.3f} "
                    f"{mean(r.value for r in group):.3f}"
                )
        dormant = [
            by_key[i, p, "appear", p, "end"] for i in range(N) if by_key[i, p, "appear", p, "end"].dormant
        ]
        print(
            f"  {len(dormant)} dormant; {sum(r.observed > 0 for r in dormant)} tried again; "
            f"{sum(r.decoder == 1 for r in dormant)} ended with both responses correct."
        )


def example(i):
    for row in block(i):
        if row.world == "appear" and row.stage == "end":
            print(row)


def read(path):
    with path.open(newline="") as src:
        return [
            Readout(**{k: Readout.__annotations__[k](v) for k, v in row.items()})
            for row in csv.DictReader(src)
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
