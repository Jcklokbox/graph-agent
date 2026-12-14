"""What if probing a neglected option pays half as much?

From development/: python -m eval.scripts.return_mild --example 0
"""

from eval.scripts.return_together import N, Result, pair
from eval.scripts.return_together import display as compare
from eval.scripts.revision_blind import Tape
from eval.scripts.revision_probe import main

START, BETTER = 2121000, 0.80
POLICIES = ("off", "sample", "thompson", "informed", "season")


def block(i):
    tape = Tape(i, start=START)
    return [r for p in POLICIES for r in pair(i, p, tape, better_rate=BETTER)]


def display(rows):
    print(f"Advantage of switching if improved: {BETTER - 0.65:.2f} per immediate choice")
    compare(rows, policies=POLICIES)


def example(i):
    print(*pair(i, "season", Tape(i, start=START), better_rate=BETTER), sep="\n")


if __name__ == "__main__":
    main(__doc__, N, block, display, example, Result)
