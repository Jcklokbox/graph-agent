"""Interventions on one optional learner, plus its strongest cheap challengers.

Original laws, worlds and prices are not modified. No evaluator import in
the package under test. Construct a new instance for each paid lifetime.
"""

from functools import partial
from hashlib import sha256
from pathlib import Path

from revisit.riskdev import Linked, Radar
from revisit.stack import Stack
from revisit.track import BOOKS, OLD, factory

PRODUCT = "bed0dccb6594aa5504ef7e6ef3c69ba64481faec8f26d0b779207287ecb62a8b"
NOTEBOOKS = (*BOOKS, "radar", "stack", "linked")
REMOVALS = ("no-clock", "no-price", "no-surprise", "no-links", "no-report", "no-carry", "no-edge", "no-loop")
FAST = ("candidate", "revisit", *NOTEBOOKS, *REMOVALS)
FULL = (*FAST, *OLD)


def check_source():
    import graph_agent.revisit as code

    if sha256(Path(code.__file__).read_bytes()).hexdigest() != PRODUCT:
        raise ValueError("Expected the frozen product on PYTHONPATH")
    return code


def build(key):
    code = check_source()
    if key in ("revisit", *BOOKS, *OLD):
        return factory(key)
    if key in ("stack", "radar", "linked"):
        return {"stack": Stack, "radar": Radar, "linked": Linked}[key]
    if key not in FULL:
        raise ValueError("Unknown intervention")
    learner = partial(code.RevisitAgent, 4, 2, 3)
    if key == "candidate":
        return learner
    if key == "no-clock":
        return partial(learner, price=0.0, retention=1.0)
    if key == "no-price":
        return partial(learner, price=0.0)

    class Thin(code._Views):
        """Age the evidence itself before a paid outcome; no surprise-dependent restoration."""

        def learn(self, a, r, retention):
            cells = [(row, a) for row in self.rows]
            cells.extend((row, int(a != target)) for target, row in self.targets)
            chosen = (row.rate(j) for row, j in cells)
            self.weights = code._revise(self.weights, self.prior, chosen, r)
            for row, j in cells:
                code._Row.visit(row, j, r, retention)

    class OrdinaryClock(code._Returns):
        """Use only the opportunity clock, never a separate one for a conditional transition."""

        def predict(self, previous, ordinary, price):
            now, future, _, _ = super().predict(previous, ordinary, price)
            zeros = (0.0,) * len(ordinary)
            return now, future, zeros, zeros

    class Ablated(code.RevisitAgent):
        def __init__(self, seed):
            super().__init__(4, 2, 3, seed)
            if key == "no-surprise":
                self.views = Thin(3, 2)
            if key == "no-links":
                v = self.views
                v.contrasts, v.by_sign, v.matches = [], [], []
                raw = v.prior[: len(v.keys)]
                v.weights = v.prior = [p / sum(raw) for p in raw]
            if key == "no-report":
                self.questions = ()

        def _site(self, f):
            if f in self.sites:
                return self.sites[f]
            site = super()._site(f)
            if key == "no-edge":
                site.motion = lambda sites: (0.0, 0.0)
            if key == "no-loop":
                site.models = (OrdinaryClock(2, False), OrdinaryClock(2, True))
            if key == "no-carry":
                # Both history predictors copy the ordinary prediction.
                for model in site.models:
                    model.support = lambda: 0.0
                    model.predict = lambda prev, p, price: (p, (0.0, 0.0), (0.0, 0.0), (0.0, 0.0))
            return site

    return Ablated
