import unittest

from research.life_agent import LifeAgent, SeparateAgent


class TestTwoClocks(unittest.TestCase):
    def test_only_chosen_clock_gets_evidence_but_both_rates_age(self):
        a, b = LifeAgent(2), SeparateAgent(2)
        x, y = (0, 0), (1, 1)
        for t in range(22):
            for m in (a, b):
                m._record(x, 0, 1, y)
                m._record(y, 1, 1, x)
        split = b.places[x].ordinary
        self.assertNotEqual(split.beliefs[0], split.beliefs[1])
        self.assertEqual(split.beliefs[1], (1 / 6,) * 6)
        for p, q in zip(a.places[x].ordinary.records, split.records):
            self.assertEqual(p.rows, q.rows)
        original = split.beliefs[0]
        before = split.view.rates[0]
        b._record(x, 1, 0, y)
        self.assertEqual(original, split.beliefs[0])
        self.assertLess(split.view.rates[0], before)
        self.assertLess(split.view.rates[1], 0.5)

    def test_action_specific_credit_is_exactly_what_is_explained(self):
        agent = SeparateAgent(2)
        x = (0, 1)
        for i in range(60):
            agent._record(x, i % 2, i % 2 == 0 or i % 12 < 6, x)
        d = agent.offer(x)
        self.assertEqual(len(d.returns), 2)
        self.assertGreater(d.returns[0], d.returns[1])
        for a, n in enumerate(d.returns):
            self.assertAlmostEqual(d.credit[a], n * d.current.weights[1] * d.trials[a].gain)
            self.assertIn(f"action {a}: visit-clock weight", d.explain(a))
        self.assertIn(f"{d.returns[0]:.2f}, {d.returns[1]:.2f}", d.explain(1))
