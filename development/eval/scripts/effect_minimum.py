"""What can be removed from the renewed actor on the exact same lives?

From development/: python -m eval.scripts.effect_minimum --example 0
"""

from pathlib import Path

from eval.scripts.effect_refresh import SITES, START, Field, N, Result, run
from eval.scripts.effect_refresh import display as compare
from eval.scripts.revision_probe import main, read
from research.outcome_agent import NONE
from research.renew_agent import RenewAgent

ARCHIVE = Path(__file__).resolve().parents[2] / "results/effects/refresh.csv"


class Plain(RenewAgent):
    questions = (NONE,)


class Now(RenewAgent):
    anticipate_return = False


class Next(RenewAgent):
    def continuation(self, plan):
        return plan.next_only


CONTROLS = {"plain": Plain, "now": Now, "next": Next}


def block(i, start=START):
    field = Field(i, start=start, roles=SITES)
    return [run(i, field, p, factory=factory) for p, factory in CONTROLS.items()]


def display(rows):
    if any(r.policy not in CONTROLS for r in rows):
        raise ValueError("Unexpected comparison")
    saved = [r for r in read(ARCHIVE, Result) if r.policy == "renew"]
    compare(rows + saved, policies=(*CONTROLS, "renew"))


def example(i):
    field = Field(i, start=START, roles=SITES)
    print(run(i, field, "next", True, factory=Next))


if __name__ == "__main__":
    main(__doc__, N, block, display, example, Result)
