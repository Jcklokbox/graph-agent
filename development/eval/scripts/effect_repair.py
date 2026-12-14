"""Did the uncontrolled change hypothesis repair the old regression?

Same exposed single-frame histories as effect_retain, not a held-out test.
From development/: python -m eval.scripts.effect_repair --example 0
"""

from eval.scripts.effect_refresh import ACTORS
from eval.scripts.effect_retain import BASE, EARLIER
from eval.scripts.return_fork import START, N, summary
from eval.scripts.revision_probe import Result, history, main, read

NEW = ("fixed", "renew")


def actor(n, seed, p):
    return ACTORS[p](n, seed)


def block(i, start=START):
    return [r for p in NEW for r in history(i, p, start=start, factory=actor)]


def display(rows):
    if any(r.policy not in NEW for r in rows):
        raise ValueError("Unexpected comparison")
    old = [r for r in read(BASE / "return/revisit.csv", Result) if r.policy in EARLIER]
    old.extend(r for r in read(BASE / "effects/retain.csv", Result) if r.policy == "mark")
    lengths = {r.tape: r.length for r in old if r.policy == "mark"}
    if any(lengths.get(r.tape) != r.length for r in rows + old):
        raise ValueError("Mismatched prefix length")
    summary(rows + old, (*EARLIER, "mark", *NEW))


def example(i):
    print(*block(i), sep="\n")


if __name__ == "__main__":
    main(__doc__, N, block, display, example, Result)
