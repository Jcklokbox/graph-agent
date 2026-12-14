"""What if controllable consequences and independent change coexist?

From development/: python -m eval.scripts.effect_refresh --example 0
"""

from dataclasses import dataclass
from itertools import product
from statistics import mean

from eval.scripts.effect_mixed import Field, live
from eval.scripts.effect_outcomes import payoff
from eval.scripts.quiet_probe import paired
from eval.scripts.revision_probe import Direct, main
from research.outcome_agent import OutcomeAgent
from research.renew_agent import RenewAgent
from research.season_agent import SeasonAgent

N, START = 12, 3620000
SITES = ("spent", "plant", "steady", "silent")


class Fixed(RenewAgent):
    replacement = 0


ACTORS = {
    "thompson": lambda n, seed: Direct(seed, True),
    "season": SeasonAgent,
    "mark": OutcomeAgent,
    "fixed": Fixed,
    "renew": RenewAgent,
}


class Places:
    """The evaluator, never passed to the agent. Count only local visits."""

    def __init__(self):
        # The common fair first visit is handled in live().
        self.times = {"steady": 1, "silent": 1}
        self.alternatives = {"steady": 0, "silent": 0}

    def __call__(self, k, take, old, won, long):
        if k not in self.times:
            return payoff(k, take, old, won, long)
        self.times[k] += 1
        changed = self.times[k] > 100
        if changed:
            self.alternatives[k] += not take
        if take:
            return 0.65
        return 0.95 if changed and k == "silent" else 0.35


@dataclass
class Result:
    tape: int
    policy: str
    steps: int
    earned: int
    spent: float
    plant: float
    steady: float
    silent: float
    answer: float
    early: float


def run(i, field, p, trace=False, *, factory=None):
    actor = (factory or ACTORS[p])(3, field.seed)
    places = Places()
    rows = live(i, field, p, actor=actor, site_rate=places, trace=trace)
    by = {r.role: r for r in rows}
    fractions = []
    for k in ("steady", "silent"):
        n = by[k].n
        if places.times[k] != n or n <= 100:
            raise AssertionError("Insufficient or mismatched visits")
        fractions.append(places.alternatives[k] / (n - 100))
    return Result(
        i,
        p,
        sum(r.n for r in rows),
        sum(r.earned for r in rows),
        by["spent"].earned / by["spent"].n,
        by["plant"].earned / by["plant"].n,
        *fractions,
        by["answer"].correct / by["answer"].n,
        by["answer"].early / 48,
    )


def block(i, start=START):
    field = Field(i, start=start, roles=SITES)
    return [run(i, field, p) for p in ACTORS]


def display(rows, *, policies=tuple(ACTORS)):
    by_key = {(r.tape, r.policy): r for r in rows}
    keys = set(product(range(N), policies))
    if set(by_key) != keys or len(keys) != len(rows):
        raise ValueError("Missing or repeated life")
    if any(r.steps != by_key[r.tape, "renew"].steps or not 0 <= r.earned <= r.steps for r in rows):
        raise ValueError("Mismatched life lengths")
    print(
        "Reward/step, Spent, Plant; alternative after 100 on Steady and Silent; correct delayed, first 24 after remaps."
    )
    scores = {}
    for p in policies:
        group = [by_key[i, p] for i in range(N)]
        scores[p] = [
            [r.earned / r.steps, r.spent, r.plant, r.steady, r.silent, r.answer, r.early] for r in group
        ]
        print(f"{p:10}", *(f"{mean(c):.4f}" for c in zip(*scores[p])))
    print("Renew minus control, paired SE over complete lives.")
    for p in policies:
        if p == "renew":
            continue
        d = list(zip(*([u - v for u, v in zip(x, y)] for x, y in zip(scores["renew"], scores[p]))))
        print(
            f"{p:10} overall {paired(d[0])}, spent {paired(d[1])}, plant {paired(d[2])}, steady {paired(d[3])}, silent {paired(d[4])}, answer {paired(d[5])}, {sum(v > 0 for v in d[0])} wins, {d[0].count(0)} ties"
        )


def example(i):
    print(run(i, Field(i, start=START, roles=SITES), "renew", True))


if __name__ == "__main__":
    main(__doc__, N, block, display, example, Result)
