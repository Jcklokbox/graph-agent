"""Did giving local actions consequences lose adaptation to a silent change?

The exact old fork histories, not new independent evidence.
From development/: python -m eval.scripts.effect_retain --example 0
"""

from pathlib import Path

from eval.scripts.return_fork import START, N, summary
from eval.scripts.revision_probe import Result, history, main, read
from research.effect_agent import EffectAgent
from research.outcome_agent import OutcomeAgent

BASE = Path(__file__).resolve().parents[2] / "results"
EARLIER = ("season", "thompson", "local")
NEW = {"carry": EffectAgent, "mark": OutcomeAgent}


def actor(n, seed, p):
    return NEW[p](n, seed)


def block(i, start=START):
    return [r for p in NEW for r in history(i, p, start=start, factory=actor)]


def display(rows):
    if any(r.policy not in NEW for r in rows):
        raise ValueError("Unexpected comparison")
    old = [r for r in read(BASE / "return/revisit.csv", Result) if r.policy in EARLIER]
    old.extend(r for r in read(BASE / "life/follow.csv", Result) if r.policy == "separate")
    lengths = {r.tape: r.length for r in old if r.policy == "season"}
    if any(lengths.get(r.tape) != r.length for r in rows + old):
        raise ValueError("Mismatched prefix length")
    summary(rows + old, (*EARLIER, "separate", *NEW))


def example(i):
    print(*block(i), sep="\n")


if __name__ == "__main__":
    main(__doc__, N, block, display, example, Result)
