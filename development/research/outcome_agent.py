"""What marks the next visit: trying, succeeding, failing or neither?

A second, competing ordinary model for the same actor. Group the four
possible local (action, outcome) pairs into two classes. Score the
groupings on actual choices. There is no designated 'harvest' event.
"""

from dataclasses import dataclass
from itertools import product
from math import exp, log

from research.effect_agent import EffectAgent
from research.effects import Estimate, Plan, bucket, counts
from research.signal_agent import Table

# Fix the first pair to class zero, since relabelling classes is not
# a new partition. This gives one constant and seven genuine splits.
PARTITIONS = tuple((0, *tail) for tail in product((0, 1), repeat=3))
NONE, OUTCOME, ACTION = PARTITIONS[0], (0, 1, 0, 1), (0, 0, 1, 1)
GAP = None
QUESTIONS = (*PARTITIONS, GAP)


def name(question):
    if question is GAP:
        return "elapsed group"
    if question == NONE:
        return "no history"
    return "previous (action, outcome) in " + str(tuple(divmod(i, 2) for i, x in enumerate(question) if x))


def probability(question, rates):
    # For action a we know which group follows its loss and which
    # follows its win. We do NOT know which outcome it will be.
    return tuple((1 - p) * question[2 * a] + p * question[2 * a + 1] for a, p in enumerate(rates))


def relative(rates, successors):
    """Solve two average reward equations by trying four policies.

    With policy (i,j), d = r1j + q1j*d - r0i - q0i*d.
    Accept only a solution where both prescribed choices are optimal.
    Both states communicate under some policy for genuine partitions
    with interior probabilities. A zero denominator can skip that policy.
    """
    left, right = rates
    q, s = successors
    if max(left) == max(right):
        return 0.0
    for i, j in product((0, 1), repeat=2):
        denominator = 1 - s[j] + q[i]
        if denominator <= 0:
            continue
        d = (right[j] - left[i]) / denominator
        if (
            left[i] + q[i] * d >= left[1 - i] + q[1 - i] * d - 1e-10
            and right[j] + s[j] * d >= right[1 - j] + s[1 - j] * d - 1e-10
        ):
            return d
    raise ArithmeticError("No consistent recurrent policy")


@dataclass(frozen=True, slots=True)
class MarkPlan(Plan):
    carry: float
    next_only: float

    @property
    def difference(self):
        return self.carry


@dataclass(frozen=True, slots=True)
class MarkEstimate(Estimate):
    won: int | None = None
    leading: str = "unseen"

    def explain(self):
        return (
            f"last local pair {(self.previous, self.won)}, gap {self.gap}, "
            f"rates {self.rates}, leading group: {self.leading}"
        )


class Marks:
    """One grouping shared by the two current actions, with distinct rates."""

    label = staticmethod(name)

    def __init__(self, motion, questions=QUESTIONS):
        if not questions:
            raise ValueError("At least one grouping is required")
        self.motion, self.questions = motion, questions
        self.last = self.previous = self.won = None
        self.visits = 0
        self.cells = {}
        self.log_mass = [0.0] * len(questions)
        self.weights = (1 / len(questions),) * len(questions)

    @property
    def gap(self):
        return 0 if self.last is None else self.motion.events - self.last

    def group(self, question):
        if question is GAP:
            return bucket(self.gap)
        return question[2 * self.previous + self.won]

    def rates(self, question, state, rng=None):
        def read(a):
            cell = self.cells.get((question, state, a))
            if rng is None:
                return cell.mean() if cell else 0.5
            draw = (cell or Table()).sample(rng)
            return min(1 - 1e-12, max(1e-12, draw))

        return read(0), read(1)

    @property
    def view(self):
        if self.previous is None:
            return MarkEstimate()
        return self.at(self.previous, self.won, self.gap)

    def at(self, previous, won, gap):
        """Read a different possible last event; leave the evidence fixed."""
        absence = bucket(gap)
        left = right = choice = elapsed = 0.0
        for question, w in zip(self.questions, self.weights):
            state = absence if question is GAP else question[2 * previous + won]
            a, b = self.rates(question, state)
            left += a * w
            right += b * w
            if question is GAP:
                elapsed += w
            elif question not in (NONE, OUTCOME):
                choice += w
        k = max(range(len(self.weights)), key=self.weights.__getitem__)
        return MarkEstimate(
            (left, right),
            self.visits,
            previous=previous,
            gap=gap,
            uses=(choice, choice),
            pauses=(elapsed, elapsed),
            won=won,
            leading=f"{self.label(self.questions[k])} ({self.weights[k]:.3f})",
        )

    def evidence(self):
        lines = [f"Visits {self.visits}; wins/trials after first visit by current action (0, 1)"]
        for question, weight in sorted(zip(self.questions, self.weights), key=lambda x: -x[1]):
            lines.append(f"{weight:.3f}: {self.label(question)}")
            groups = sorted({s for q, s, _ in self.cells if q == question})
            for state in groups:
                row = [counts(self.cells.get((question, state, a))) for a in (0, 1)]
                lines.append(f"  group {state}: {row[0]}, {row[1]}")
        return "\n".join(lines)

    def fit(self, question, rng):
        state = self.group(question)
        if question in (NONE, GAP):
            return MarkPlan(
                self.rates(question, state, rng),
                (self.label(question), "no controlled successor"),
                (),
                0.0,
                0.0,
            )
        rates = tuple(self.rates(question, i, rng) for i in (0, 1))
        transitions = tuple(probability(question, row) for row in rates)
        d = relative(rates, transitions)
        now = transitions[state]
        contrast = now[1] - now[0]
        short = max(rates[1]) - max(rates[0])
        description = f"group {state}, next group 1 given actions {now}, relative value {d:+.5f}"
        return MarkPlan(rates[state], (self.label(question), description), (), contrast * d, contrast * short)

    def plan(self, rng=None):
        if self.previous is None:
            return MarkPlan((0.5, 0.5), ("unseen", "unseen"), (), 0.0, 0.0)
        if rng is not None:
            return self.fit(rng.choices(self.questions, weights=self.weights)[0], rng)
        # A diagnostic without sampling: average each model's own
        # comparison, rather than inventing one common hidden state.
        plans = [self.fit(question, None) for question in self.questions]
        carry = sum(w * p.carry for p, w in zip(plans, self.weights))
        short = sum(w * p.next_only for p, w in zip(plans, self.weights))
        return MarkPlan(self.view.rates, ("mean", "model-specific continuations"), (), carry, short)

    def observe(self, action, won):
        if self.previous is not None:
            if self.gap < 1:
                raise RuntimeError("Two observations at one decision")
            for k, question in enumerate(self.questions):
                key = question, self.group(question), action
                cell = self.cells.setdefault(key, Table())
                p = cell.mean()
                self.log_mass[k] += log(p if won else 1 - p)
                cell.observe(won)
            top = max(self.log_mass)
            raw = [exp(x - top) for x in self.log_mass]
            z = sum(raw)
            self.weights = tuple(w / z for w in raw)
        self.last = self.motion.events
        self.previous, self.won = action, won
        self.visits += 1


class OutcomeAgent(EffectAgent):
    """Replace the choice-only local memory; no extra vote or reward."""

    questions = QUESTIONS

    def memory_type(self, renewal):
        return Marks(self.motion, self.questions)
