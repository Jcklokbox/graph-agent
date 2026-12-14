"""Did an earlier observation still matter in the joint trial?

From development/: python -m eval.scripts.return_ablate --example 0
"""

from copy import copy
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

from eval.scripts.quiet_probe import paired
from eval.scripts.return_together import START, N, State, play
from eval.scripts.return_together import Result as Life
from eval.scripts.revision_blind import TRIALS, LastRead, Tape
from eval.scripts.revision_probe import main, read
from research.season_agent import SeasonAgent

HISTORY = Path(__file__).resolve().parents[2] / "results/return/together.csv"
POLICIES = ("season", "last", "null")


class LastStep(SeasonAgent):
    registers = LastRead


@dataclass(frozen=True)
class Result:
    tape: int
    policy: str
    steps: int
    delayed: int
    early: int
    late: int


def unrelated(tape):
    altered = copy(tape)
    altered.rounds = [replace(r, target=r.unrelated) for r in tape.rounds]
    return altered


def trial(i, tape, p):
    rng = Random(tape.seed + 281)
    rng.randint(136, 184)  # skip the same unused change date as in the steady twin
    best = rng.randrange(2)
    if p == "null":
        tape = unrelated(tape)
    actor = {"last": LastStep, "null": SeasonAgent}[p]
    s = State(actor(3, tape.seed), (*tape.rounds[0].frames[0], 0.5))
    play(s, tape, range(TRIALS), best)
    if s.agent.motion.events != s.steps:
        raise AssertionError("Mismatched opportunity counts")
    return Result(i, p, s.steps, s.delayed, s.early, s.late)


def block(i):
    tape = Tape(i, start=START)
    ref = [
        Result(i, "season", r.steps, r.delayed, r.early, r.late)
        for r in read(HISTORY, Life)
        if r.tape == i and r.world == "steady" and r.policy == "season"
    ]
    return ref + [trial(i, tape, p) for p in POLICIES[1:]]


def display(rows):
    by_key = {(r.tape, r.policy): r for r in rows}
    keys = set(product(range(N), POLICIES))
    if len(rows) != len(keys) or set(by_key) != keys:
        raise ValueError("Missing or repeated life")
    print("Delayed correct, early after remap, late in each phase")
    for p in POLICIES:
        group = [by_key[i, p] for i in range(N)]
        if any(r.steps != by_key[r.tape, "season"].steps for r in group):
            raise ValueError("Mismatched histories")
        print(
            f"{p:10}",
            *(
                f"{mean(getattr(r, k) for r in group) / length:.4f}"
                for k, length in [("delayed", TRIALS), ("early", 48), ("late", 96)]
            ),
        )
    d = [(by_key[i, "season"].delayed - by_key[i, "last"].delayed) / TRIALS for i in range(N)]
    print(
        f"Season minus last step: {paired(d)}, {sum(x > 0 for x in d)} wins / {sum(x == 0 for x in d)} ties"
    )


def example(i):
    print(trial(i, Tape(i, start=START), "last"))


if __name__ == "__main__":
    main(__doc__, N, block, display, example, Result)
