"""One uninterrupted agent across outcome, action and time effects.

From development/: python -m eval.scripts.effect_dual --example 0
"""

from eval.scripts.effect_mixed import Field, N, Result, live
from eval.scripts.effect_mixed import display as compare
from eval.scripts.effect_outcomes import payoff
from eval.scripts.revision_probe import main
from research.effect_agent import EffectAgent
from research.effects import Estimate, counts
from research.outcome_agent import ACTION, GAP, NONE, MarkPlan, OutcomeAgent
from research.signal_agent import Table

START = 3320000
SITES = ("spent", "gap", "plant", "rain")


class Limited(OutcomeAgent):
    questions = (NONE, ACTION, GAP)


class Myopic(OutcomeAgent):
    anticipate_return = False


class Next(OutcomeAgent):
    def continuation(self, plan):
        return plan.next_only


class Pairs:
    """No grouping. Ordinary table conditioned on the whole preceding pair."""

    def __init__(self, _):
        self.cells = [[Table(), Table()] for _ in range(4)]
        self.last = None
        self.visits = 0

    @property
    def view(self):
        if self.last is None:
            return Estimate()
        return Estimate(
            tuple(c.mean() for c in self.cells[self.last]),
            self.visits,
            previous=self.last // 2,
            uses=(1.0, 1.0),
            pauses=(0.0, 0.0),
        )

    def evidence(self):
        lines = [f"Visits {self.visits}; wins/trials after first visit by current action (0, 1)"]
        for i, row in enumerate(self.cells):
            lines.append(f"  previous {divmod(i, 2)}: {counts(row[0])}, {counts(row[1])}")
        return "\n".join(lines)

    def plan(self, rng=None):
        if self.last is None:
            return MarkPlan((0.5, 0.5), ("unseen", "unseen"), (), 0.0, 0.0)
        rows = [tuple(c.sample(rng) if rng is not None else c.mean() for c in row) for row in self.cells]
        now = rows[self.last]
        future = tuple((1 - p) * max(rows[2 * a]) + p * max(rows[2 * a + 1]) for a, p in enumerate(now))
        d = future[1] - future[0]
        return MarkPlan(now, ("whole preceding pair", "one return"), (), d, d)

    def observe(self, u, won):
        if self.last is not None:
            self.cells[self.last][u].observe(won)
        self.last = 2 * u + won
        self.visits += 1


class PairNext(EffectAgent):
    memory_type = Pairs


ACTORS = {
    "old": EffectAgent,
    "pair-next": PairNext,
    "limited": Limited,
    "now": Myopic,
    "next": Next,
    "mark": OutcomeAgent,
}


def run(i, field, p, trace=False):
    return live(i, field, p, actor=ACTORS[p](3, field.seed), site_rate=payoff, trace=trace)


def block(i, start=START):
    field = Field(i, start=start, roles=SITES)
    return [r for p in ACTORS for r in run(i, field, p)]


def display(rows):
    compare(rows, policies=tuple(ACTORS), sites=SITES)


def example(i):
    print(*run(i, Field(i, start=START, roles=SITES), "mark", True), sep="\n")


if __name__ == "__main__":
    main(__doc__, N, block, display, example, Result)
