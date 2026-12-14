"""What happens to the remembered event while current choices are being tested?

From development/: python -m eval.scripts.return_stress --example 0
"""

from pathlib import Path

from eval.scripts.return_fork import actor
from eval.scripts.revision_blind import Tape
from eval.scripts.revision_probe import main, read
from eval.scripts.revision_stress import N, Result, summary, trial

HISTORY = Path(__file__).resolve().parents[2] / "results/revision/stress.csv"
POLICIES = ("paths", "informed", "share", "off", "return")


def block(i):
    old = [r for r in read(HISTORY, Result) if r.tape == i and r.policy in POLICIES[:3]]
    tape = Tape(i, start=1680000)
    return old + [trial(i, tape, p, factory=actor) for p in POLICIES[3:]]


def display(rows):
    summary(rows, POLICIES, "return")


def example(i):
    print(trial(i, Tape(i, start=1680000), "return", factory=actor))


if __name__ == "__main__":
    main(__doc__, N, block, display, example, Result)
