"""Did changing the ages of event memories repair the two-job loss?

From development/: python -m eval.scripts.return_season --example 0
"""

from pathlib import Path

from eval.scripts.revision_blind import Tape
from eval.scripts.revision_probe import main, read
from eval.scripts.revision_stress import N, Result, summary, trial
from research.season_agent import SeasonAgent

HISTORY = Path(__file__).resolve().parents[2] / "results/return/stress.csv"
POLICIES = ("paths", "informed", "share", "off", "return", "season")


def actor(sensors, seed, policy):
    if policy != "season":
        raise ValueError(policy)
    return SeasonAgent(sensors, seed)


def assess(i):
    return trial(i, Tape(i, start=1680000), "season", factory=actor)


def block(i):
    return [r for r in read(HISTORY, Result) if r.tape == i] + [assess(i)]


def display(rows):
    summary(rows, POLICIES, "season")


def example(i):
    print(assess(i))


if __name__ == "__main__":
    main(__doc__, N, block, display, example, Result)
