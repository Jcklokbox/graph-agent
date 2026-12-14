"""What if future responses were imagined by looking only at the arrival path?

This deliberate mismatch is an ablation, NOT the default actor. All
current predictions, learning and sensory inputs remain unchanged.

From development/: python -m eval.scripts.revision_contrast --example 0
"""

from dataclasses import replace
from pathlib import Path

from eval.scripts.quiet_life import TRIPS, Life, N, Segment, episode
from eval.scripts.revision_life import summary
from eval.scripts.revision_probe import main, read
from research.event_agent import EventAgent

HISTORY = Path(__file__).resolve().parents[2] / "results/revision/open.csv"
POLICIES = ("paths", "share", "imagine")


class ImaginePaths(EventAgent):
    def _forecast(self, x, predecessor, rng=None, *, source=None):
        f = super()._forecast(x, predecessor, rng, source=source)
        # Keep the draws in the same order. Intervene only on which
        # already-sampled what-if response is used for planning.
        return f if rng is None else replace(f, selected=0)


def assess(i, tape):
    a = ImaginePaths(4, tape.seed, share=True)
    records = episode(i, tape, "imagine", agent=a)
    if sum(r.visits for r in records) != TRIPS:
        raise AssertionError("Incomplete life")
    return records


def block(i):
    reference = [r for r in read(HISTORY, Segment) if r.tape == i and r.policy in POLICIES[:-1]]
    return reference + assess(i, Life(i))


def display(rows):
    summary(rows, POLICIES)


def example(i):
    for r in assess(i, Life(i)):
        print(r)


if __name__ == "__main__":
    main(__doc__, N, block, display, example, Segment)
