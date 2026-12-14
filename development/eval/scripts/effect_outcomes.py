"""An attempt, its outcome, or neither? Local learning without warmup.

From development/: python -m eval.scripts.effect_outcomes --example 0
"""

from dataclasses import dataclass
from itertools import product
from random import Random
from statistics import mean
from types import SimpleNamespace

from eval.scripts.effect_local import Local, Recent, best
from eval.scripts.quiet_probe import paired
from eval.scripts.revision_probe import main
from research.outcome_agent import ACTION, GAP, NONE, OUTCOME, QUESTIONS, Marks
from research.signal_agent import Table

N, START, LENGTH = 24, 3210000, 256
KINDS = ("spent", "mistake", "touch", "plant", "rain", "gap")
POLICIES = ("habit", "pair-next", "old", "limited", "now", "next", "mark")


def payoff(kind, take, used, won, long):
    if kind in ("plant", "rain"):
        opened = won and (used or kind == "rain")
        return 0.40 if take else (0.95 if opened else 0.45)
    empty = {"spent": used and won, "mistake": used and not won, "touch": used, "gap": not long}
    return (0.05 if empty[kind] else 0.65) if take else 0.18


def correct_split(kind, a):
    # Evaluator only. Fix complement orientation by placing (0,0) in group 0.
    if kind in ("touch", "rain", "gap"):
        return {"touch": ACTION, "rain": OUTCOME, "gap": GAP}[kind]
    k = 2 * a + int(kind != "mistake")
    return tuple(int((j == k) != (k == 0)) for j in range(4))


class PairNext:
    """Full previous-pair table. Draw immediate and next rates once."""

    def __init__(self, seed):
        self.rng = Random(seed)
        self.cells = [[Table(), Table()] for _ in range(4)]
        self.previous = None

    def choose(self, at):
        if self.previous is None:
            return self.rng.randrange(2)
        rows = [[cell.sample(self.rng) for cell in pair] for pair in self.cells]
        scores = []
        for a, p in enumerate(rows[self.previous]):
            scores.append(p + (1 - p) * max(rows[2 * a]) + p * max(rows[2 * a + 1]))
        return best(self.rng, scores[1] - scores[0])

    def observe(self, u, won):
        if self.previous is not None:
            self.cells[self.previous][u].observe(won)
        self.previous = 2 * u + won


class Marked:
    def __init__(self, seed, policy):
        self.policy, self.rng = policy, Random(seed)
        self.time = SimpleNamespace(events=0)
        forms = (NONE, ACTION, GAP) if policy == "limited" else QUESTIONS
        self.model = Marks(self.time, forms)

    def choose(self, at):
        self.time.events = at
        plan = self.model.plan(self.rng)
        d = {"now": 0.0, "next": plan.next_only}.get(self.policy, plan.difference)
        return best(self.rng, plan.rates[1] - plan.rates[0] + d)

    def observe(self, u, won):
        self.model.observe(u, won)


def learner(seed, p):
    if p == "habit":
        return Recent(seed, "habit")
    if p == "pair-next":
        return PairNext(seed)
    if p == "old":
        return Local(seed, "carry")
    return Marked(seed, p)


@dataclass
class Result:
    tape: int
    world: str
    policy: str
    earned: int
    expected: float
    mass: float
    after_a: float
    after_b: float


def check(m, kind, a):
    # Read a possible prior success versus failure with the trained
    # table and the time gap held fixed. No invented outcomes are learned.
    target = 1 - a if kind in ("plant", "rain") else a
    mass = dict(zip(m.questions, m.weights)).get(correct_split(kind, a), 0.0)

    def contrast(previous):
        return m.at(previous, 1, 3).rates[target] - m.at(previous, 0, 3).rates[target]

    return mass, contrast(a), contrast(1 - a)


def run(i, kind, p, seed, a, tape):
    agent = learner(seed, p)
    used = won = earned = at = 0
    expected = 0.0
    for j, (gap, coin) in enumerate(tape):
        at += gap
        u = agent.choose(at)
        prob = payoff(kind, u == a, used, won, gap == 7) if j else 0.5
        used, won = u == a, int(coin < prob)
        agent.observe(u, won)
        earned += won
        expected += prob
    diagnostics = check(agent.model, kind, a) if isinstance(agent, Marked) else (0.0,) * 3
    return Result(i, kind, p, earned, expected, *diagnostics)


def block(i, start=START):
    rng = Random(start + i)
    seed, a = rng.getrandbits(64), rng.randrange(2)
    tape = [(rng.choice((3, 7)), rng.random()) for _ in range(LENGTH)]
    return [run(i, k, p, seed, a, tape) for k in KINDS for p in POLICIES]


def display(rows):
    by = {(r.tape, r.world, r.policy): r for r in rows}
    keys = set(product(range(N), KINDS, POLICIES))
    if set(by) != keys or len(keys) != len(rows):
        raise ValueError("Missing or repeated histories")
    scores = {}
    print("Actual reward per visit:", *KINDS, "equal-weight mean")
    for p in POLICIES:
        scores[p] = [[by[i, k, p].earned / LENGTH for k in KINDS] for i in range(N)]
        m = list(map(mean, zip(*scores[p])))
        print(f"{p:10}", *(f"{v:.4f}" for v in m + [mean(m)]))
    print("Mark minus control; paired SE over schedules.")
    for p in POLICIES[:-1]:
        d = [[x - y for x, y in zip(a, b)] for a, b in zip(scores["mark"], scores[p])]
        print(
            f"{p:10} overall {paired(list(map(mean, d)))}, spent {paired([v[0] for v in d])}, "
            f"plant {paired([v[3] for v in d])}, rain {paired([v[4] for v in d])}"
        )
    print(
        "Mark after the last visit: correct split mass; fitted outcome contrasts after A and B at fixed gap 3."
    )
    for k in KINDS:
        group = [by[i, k, "mark"] for i in range(N)]
        print(
            f"{k:10}", *(f"{mean(getattr(r, f) for r in group):.4f}" for f in ("mass", "after_a", "after_b"))
        )


def example(i):
    for r in block(i):
        if r.policy == "mark":
            print(r)


if __name__ == "__main__":
    main(__doc__, N, block, display, example, Result)
