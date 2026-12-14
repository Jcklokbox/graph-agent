"""An alternative hypothesis: nothing I do affects this site's future,
but either payoff can change while I keep using the other action.
"""

from research.outcome_agent import NONE, QUESTIONS, Marks, OutcomeAgent, name
from research.return_agent import GRID, Drift
from research.signal_agent import Table


class Arm(Table):
    """Retain the real counts for inspection. Predict with one shared clock."""

    def __init__(self, process, action):
        super().__init__()
        self.process, self.action = process, action

    def mean(self):
        return self.process.view.rates[self.action]

    def sample(self, rng):
        return rng.choices(GRID, weights=self.process.mass[self.action])[0]

    def observe(self, y):
        super().observe(y)
        # One real observation advances uncertainty in both rates once.
        # Only the chosen action supplies a likelihood and a count.
        self.process.observe(self.action, y)


class RenewingMarks(Marks):
    def __init__(self, motion, renewal, questions=QUESTIONS):
        super().__init__(motion, questions)
        if NONE not in questions:
            raise ValueError("The uncontrolled question must be present")
        self.process = Drift(renewal)
        for a in range(2):
            self.cells[NONE, 0, a] = Arm(self.process, a)

    def label(self, question):
        if question == NONE:
            return f"uncontrolled local rates, replacement probability {self.process.renewal}"
        return name(question)


class RenewAgent(OutcomeAgent):
    """Replace one of nine explanations, with the original 2% rate prior."""

    replacement = 0.02

    def memory_type(self, renewal):
        return RenewingMarks(self.motion, self.replacement, self.questions)
