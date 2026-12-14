"""What did the same event controller retain in the original mixed life?

From development/: python -m eval.scripts.revision_open --example 0
"""

from pathlib import Path

from eval.scripts.quiet_life import Life, N, Segment, episode
from eval.scripts.revision_life import summary
from eval.scripts.revision_probe import main, read
from research.event_agent import EventAgent

HISTORY = Path(__file__).resolve().parents[2] / "results/revision/life.csv"
POLICIES = ("paths", "revise", "share")


def compare(i, tape):
    return episode(i, tape, "share", agent=EventAgent(4, tape.seed, share=True))


def reference(i):
    return [r for r in read(HISTORY, Segment) if r.tape == i and r.policy in POLICIES[:-1]]


def block(i):
    return reference(i) + compare(i, Life(i))


def display(rows):
    summary(rows, POLICIES)


def example(i):
    for r in compare(i, Life(i)):
        print(r)


if __name__ == "__main__":
    main(__doc__, N, block, display, example, Segment)
