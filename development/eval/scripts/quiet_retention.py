"""Retention audit: one fixed OriginAgent configuration on the earlier tapes.

These are reused episodes, not an independent transfer panel. A fresh
agent per history. From development/: python -m eval.scripts.quiet_retention --example 0
"""

import csv
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from statistics import mean

from eval.behavior import arguments, run
from eval.scripts import link_revision as route
from eval.scripts import quiet_probe as quiet
from eval.scripts.signal_probe import LENGTH, episode
from research.origin_agent import OriginAgent

N = 48
ROUTES = ("steady", "turn", "noise", "noisy-turn")
WORLDS = (*quiet.WORLDS, *ROUTES)
ROOT = Path(__file__).resolve().parents[2] / "results"


def actor(seed):
    return OriginAgent(2, seed, pairs=True)


@dataclass(frozen=True)
class Result:
    tape: int
    world: str
    earned: int
    count: int
    eligible: int
    alarms: int


def block(i):
    s = quiet.scene_for(i)
    trials = [episode(s, w, "pairs", agent=actor(s.seed)) for w in quiet.WORLDS]
    quiet.check_silence(s, *trials)
    records = []
    for trial in trials:
        r = quiet.summarize(i, s, trial)
        records.append(Result(i, r.world, r.earned, r.late, r.late_possible, 0))
    directed = {w: route.episode(i, "pairs", w, factory=actor) for w in ROUTES}
    for control, test in (("steady", "turn"), ("noise", "noisy-turn")):
        _, a, r = directed[control]
        _, b, z = directed[test]
        cut = 2 * route.HALF
        if a[: cut + 1] != b[: cut + 1] or r[:cut] != z[:cut]:
            raise AssertionError("Future route affected an earlier action")
    for row, _, _ in directed.values():
        records.append(Result(i, row.world, row.earned, row.after, route.HALF, row.later_alarms))
    return records


def previous():
    rows = {}
    for r in quiet.read(ROOT / "quiet/quiet.csv"):
        if r.policy == "previous":
            rows[r.tape, r.world] = Result(r.tape, r.world, r.earned, r.late, r.late_possible, 0)
    with (ROOT / "opportunity/revision.csv").open(newline="") as src:
        for record in csv.DictReader(src):
            r = route.Result(**{k: route.Result.__annotations__[k](v) for k, v in record.items()})
            if r.policy == "revise" and r.world in ROUTES:
                rows[r.tape, r.world] = Result(r.tape, r.world, r.earned, r.after, route.HALF, r.later_alarms)
    return rows


def display(rows):
    by_key = {(r.tape, r.world): r for r in rows}
    keys = set(product(range(N), WORLDS))
    ref = previous()
    if set(by_key) != keys or set(ref) != keys or len(keys) != len(rows):
        raise ValueError("Missing or repeated retention run")
    print(
        "Pairs vs previous. Return/trip; late purchases in the test context or correct second-half routes; tapes with a later link alarm (routes only)."
    )
    for w in WORLDS:
        steps = LENGTH if w in quiet.WORLDS else 2 * route.HALF
        current = [by_key[i, w] for i in range(N)]
        old = [ref[i, w] for i in range(N)]
        diff = [(a.earned - b.earned) / steps for a, b in zip(current, old)]

        def summarize(group, steps=steps):
            return (
                f"{mean(r.earned for r in group) / steps:.4f} "
                f"{sum(r.count for r in group) / sum(r.eligible for r in group):.3f} "
                f"{sum(r.alarms > 0 for r in group):2}"
            )

        print(f"{w:11} {summarize(current)} vs {summarize(old)}; {quiet.paired(diff)}")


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
