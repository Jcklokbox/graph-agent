"""What if we keep the questions but replace the 33 experts with four counters?

An ablation on exposed histories, not an independent replication.
From development/: python -m eval.scripts.quiet_simple --example 0
"""

import csv
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from statistics import mean

from eval.behavior import arguments, run
from eval.scripts import quiet_interactions as interactions
from eval.scripts import quiet_life as life
from eval.scripts import quiet_probe as quiet
from eval.scripts import quiet_transfer as transfer
from eval.scripts.signal_probe import LENGTH, episode
from research.origin_agent import OriginAgent, Origins

N = 24
ROOT = Path(__file__).resolve().parents[2] / "results/quiet"
POLICIES = ("counts", "decay")
WORLDS = ("pair", "gate", "absent", "appear", "life")


class Counts(quiet.Cells):
    """Same predictive evidence for the source questions, one rate per cell."""

    def observe(self, visit, hazard, dormant, signal, action, won):
        if signal is None:
            return 0.5
        w, l = self._counts(visit, hazard, 2 * signal + action)
        probability = ((w if won else l) + 0.5) / (w + l + 1)
        super().observe(visit, hazard, dormant, signal, action, won)
        return probability


class CountQuestions(Origins):
    memory = Counts


class CountActor(OriginAgent):
    prior = CountQuestions


@dataclass(frozen=True)
class Result:
    tape: int
    policy: str
    world: str
    earned: int
    frozen: float


def evaluate(i, p, *, pilot=False):
    hazard = {"counts": 0.0, "decay": 0.005}[p]
    tape = interactions.Challenge(i, start=850560 if pilot else 844800)
    data = []
    for world in ("pair", "gate"):
        learner = CountActor(4, tape.seed, pairs=True, hazard=hazard)
        r = transfer.episode(i, tape, world, "pairs", agent=learner)
        data.append(Result(i, p, world, r.novel, r.unseen))
    scene = quiet.scene_for(i, 710400 if pilot else 720000)
    trials = [
        episode(scene, w, p, agent=CountActor(2, scene.seed, pairs=True, hazard=hazard)) for w in quiet.WORLDS
    ]
    quiet.check_silence(scene, *trials)
    for r, _, _ in trials:
        data.append(Result(i, p, r.world, r.earned, -1.0))
    stream = life.Life(i, start=888000 if pilot else 892800)
    learner = CountActor(4, stream.seed, pairs=True, hazard=hazard)
    segments = life.episode(i, stream, "pairs", agent=learner)
    data.append(Result(i, p, "life", sum(r.earned for r in segments), -1.0))
    return data


def block(i):
    return [r for p in POLICIES for r in evaluate(i, p)]


def reference():
    results = {}
    for r in interactions.read(ROOT / "interactions.csv"):
        if r.policy == "pairs" and r.world in ("pair", "gate"):
            results[r.tape, r.world] = r.novel
    with (ROOT / "retention.csv").open(newline="") as src:
        for r in csv.DictReader(src):
            t, w = int(r["tape"]), r["world"]
            if t < N and w in quiet.WORLDS:
                results[t, w] = int(r["earned"])
    with (ROOT / "life.csv").open(newline="") as src:
        for r in csv.DictReader(src):
            if r["policy"] == "pairs":
                key = int(r["tape"]), "life"
                results[key] = results.get(key, 0) + int(r["earned"])
    return results


def display(rows):
    by_key = {(r.tape, r.policy, r.world): r for r in rows}
    keys = set(product(range(N), POLICIES, WORLDS))
    ref = reference()
    if set(by_key) != keys or len(keys) != len(rows) or set(ref) != set(product(range(N), WORLDS)):
        raise ValueError("Missing or repeated simplification run")
    print("Cumulative return; on pair/gate: novel trips only. Full minus counters, paired SE.")
    for w in WORLDS:
        length = life.TRIPS if w == "life" else LENGTH if w in quiet.WORLDS else transfer.NOVEL
        full = [ref[i, w] / length for i in range(N)]
        print(f"{w:7} maps {mean(full):.4f}")
        for p in POLICIES:
            group = [by_key[i, p, w] for i in range(N)]
            earned = [r.earned / length for r in group]
            diff = [x - y for x, y in zip(full, earned)]
            frozen = f", frozen {mean(r.frozen for r in group):.3f}" if group[0].frozen >= 0 else ""
            print(f"  {p:6} {mean(earned):.4f}; {quiet.paired(diff)}{frozen}")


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
        run(parser, args, N, block, display, example)
