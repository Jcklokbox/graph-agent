import pickle
import unittest
from copy import deepcopy
from itertools import product
from random import Random
from types import SimpleNamespace

from research.life_agent import Clock, LifeAgent, Lifetimes, clocks
from research.return_agent import GRID, PRIOR, Drift, mean


class TestClock(unittest.TestCase):
    def test_visit_only_equals_the_previous_fixed_law(self):
        time = SimpleNamespace(events=0)
        m = Lifetimes(time, [Clock(True, 0.02)])
        old = Drift(0.02)
        for t in range(45):
            a, y = t % 2, int(t % 3 == 0)
            m.observe(a, y)
            old.observe(a, y)
            time.events += 1 + t % 7
            for r, s in zip(m.mass, old.mass):
                for i, j in zip(r, s):
                    self.assertAlmostEqual(i, j)
            self.assertAlmostEqual(m.view.useful, sum(0.98 ** (i + 1) for i in range(t + 1)))
            self.assertAlmostEqual(m.view.visit_weight, 1)

    def test_reverse_counts_separate_exposure_and_age(self):
        time = SimpleNamespace(events=0)
        by_visit = Lifetimes(time, [Clock(True, 0.1)])
        by_time = Lifetimes(time, [Clock(False, 0.1)])
        for t in (0, 1, 6, 9):
            time.events = t
            for model in (by_visit, by_time):
                model.observe(0, 1)
        time.events = 15
        self.assertAlmostEqual(by_visit.view.useful, sum(0.9**j for j in (1, 2, 3, 4)))
        self.assertAlmostEqual(by_time.view.useful, sum(0.9**j for j in (6, 9, 14, 15)))
        self.assertGreater(by_visit.view.rates[0], by_time.view.rates[0])
        for model in (by_visit, by_time):
            self.assertAlmostEqual(model.view.rates[1], 0.5)
            self.assertAlmostEqual(sum(model.mass[1]), 1.0)

    def test_posterior_by_explicit_renewal_histories(self):
        observations = [(0, 1), (3, 0), (7, 1), (8, 1)]
        time = SimpleNamespace(events=0)
        laws = [Clock(True, 0.12), Clock(False, 0.12), Clock(False, 0.7)]
        m = Lifetimes(time, laws)
        for time.events, y in observations:
            m.observe(0, y)
        time.events = 13
        marginal = [0.0] * len(GRID)
        evidence = [0.0] * len(laws)
        for k, law in enumerate(laws):
            for resets in product((False, True), repeat=len(observations)):
                previous = 0
                row = list(PRIOR)
                for reset, (t, _) in zip(resets, observations[1:] + [(time.events, None)]):
                    prev_y = next(v for u, v in observations if u == previous)
                    row = [w * (p if prev_y else 1 - p) for p, w in zip(GRID, row)]
                    s = law.survival(t - previous)
                    if reset:
                        row = [sum(row) * (1 - s) * p for p in PRIOR]
                    else:
                        row = [w * s for w in row]
                    previous = t
                evidence[k] += sum(row)
                marginal = [a + b for a, b in zip(marginal, row)]
        z = sum(evidence)
        for j, q in enumerate(marginal):
            self.assertAlmostEqual(m.mass[0][j], q / z)
        for w, e in zip(m.beliefs[0], evidence):
            self.assertAlmostEqual(w, e / z)
        self.assertAlmostEqual(m.view.rates[0], mean(m.mass[0]))
        self.assertAlmostEqual(m.view.rates[1], 0.5)

    def test_one_outcome_per_step_and_no_privileged_clock_on_unit_gaps(self):
        time = SimpleNamespace(events=0)
        m = Lifetimes(time, clocks(0.02))
        for t in range(100):
            m.observe(t % 2, t % 3 == 0)
            with self.assertRaises(RuntimeError):
                m.observe(0, 0)
            time.events += 1
            self.assertAlmostEqual(m.view.visit_weight, 0.5)
            self.assertLessEqual(m.view.useful, 49)
        with self.assertRaises(ValueError):
            Clock(True, -1)
        with self.assertRaises(ValueError):
            Lifetimes(time, ())


class TestLifeAgent(unittest.TestCase):
    def test_predictions_do_not_tick_or_record_and_a_copy_has_its_own_clock(self):
        a = LifeAgent(2, seed=3)
        x, y = (0, 0), (1, 0)
        for i in range(18):
            a._record(x if i % 4 == 0 else y, i % 2, i % 3 == 0, y)
        old = a.offer(x)
        description = old.explain(0)
        self.assertEqual(old.returns, old.current.plain.useful)
        self.assertIn("visit-clock weight", description)
        before = pickle.dumps(a)
        for i in range(12):
            a.offer(x, Random(i))
            a.offer((1, 1), Random(i))
        self.assertEqual(before, pickle.dumps(a))
        b = deepcopy(a)
        b._record(y, 0, 1, x)
        self.assertIs(b.places[x].ordinary.motion, b.motion)
        self.assertEqual(b.offer(x).current.plain.gap, 3)
        self.assertEqual(a.offer(x), old)
        a._record(x, 0, 1, y)
        self.assertEqual(old.explain(0), description)
        self.assertEqual(a.motion.events, 19)
        self.assertEqual(a.places[x].ordinary.visits, 6)
