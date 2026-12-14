"""What did the changed event memory retain in one constant scene?

From development/: python -m eval.scripts.return_revisit --example 0
"""

from pathlib import Path

from eval.scripts.return_fork import POLICIES as EARLIER
from eval.scripts.return_fork import START, N, summary
from eval.scripts.revision_probe import Result, history, main, read
from research.season_agent import SeasonAgent

HISTORY = Path(__file__).resolve().parents[2] / "results/return/fork.csv"
POLICIES = (*EARLIER, "no_trial", "season")


def actor(n, seed, p):
    return SeasonAgent(n, seed, retention={"no_trial": 0.0, "season": 0.98}[p])


def block(i):
    old = [r for r in read(HISTORY, Result) if r.tape == i]
    return old + [r for p in POLICIES[-2:] for r in history(i, p, start=START, factory=actor)]


def display(rows):
    summary(rows, POLICIES)


def example(i):
    for r in history(i, "season", start=START, factory=actor):
        print(r)


if __name__ == "__main__":
    main(__doc__, N, block, display, example, Result)
