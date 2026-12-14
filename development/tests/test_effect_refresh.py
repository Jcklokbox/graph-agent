import pickle
import unittest
from math import log
from types import SimpleNamespace

from research.outcome_agent import NONE, QUESTIONS
from research.renew_agent import RenewingMarks
from research.return_agent import Drift


class TestRenewal(unittest.TestCase):
    def test_only_unchosen_uncertainty_not_its_count_can_change(self):
        t = SimpleNamespace(events=0)
        m = RenewingMarks(t, 0.02)
        ref = Drift(0.02)
        m.observe(1, 1)
        self.assertEqual(len(m.weights), len(QUESTIONS))
        score = 0.0
        for a, y in [(0, 1), (0, 1), (1, 0), (1, 1), (1, 0)]:
            p = ref.view.rates[a]
            score += log(p if y else 1 - p)
            t.events += 10
            m.observe(a, y)
            ref.observe(a, y)
            self.assertEqual(ref.mass, m.process.mass)
            self.assertAlmostEqual(m.log_mass[0], score)
            self.assertEqual(m.fit(NONE, None).difference, 0)
        self.assertEqual(m.cells[NONE, 0, 0].wins, 2)
        self.assertEqual(m.cells[NONE, 0, 0].losses, 0)
        self.assertEqual(m.process.view.visits, 5)
        self.assertLess(ref.view.rates[0], 2.5 / 3)
        self.assertIn("replacement probability 0.02", m.evidence())

    def test_fixed_grid_disables_the_change_but_uses_the_same_arms(self):
        t = SimpleNamespace(events=0)
        m = RenewingMarks(t, 0)
        m.observe(0, 0)
        t.events += 1
        m.observe(0, 1)
        rates = m.process.mass[0]
        for j in range(25):
            t.events += 1
            m.observe(1, j % 2)
        self.assertEqual(m.process.mass[0], rates)
        t.events += 1
        before = pickle.dumps(m)
        m.evidence()
        m.plan()
        self.assertEqual(before, pickle.dumps(m))


class TestPlaceChange(unittest.TestCase):
    def test_only_the_ignored_option_changes_after_local_visit_100(self):
        from eval.scripts.effect_refresh import Places

        m = Places()
        for _ in range(99):
            for k in ("steady", "silent"):
                self.assertEqual(m(k, False, False, 0, False), 0.35)
            m("plant", False, True, 0, True)
        self.assertEqual(m("silent", True, False, 0, False), 0.65)
        self.assertEqual(m("steady", True, False, 0, False), 0.65)
        self.assertEqual(m("silent", False, False, 0, False), 0.95)
        self.assertEqual(m("steady", False, False, 0, False), 0.35)
        self.assertEqual(m.alternatives, {"steady": 1, "silent": 1})
