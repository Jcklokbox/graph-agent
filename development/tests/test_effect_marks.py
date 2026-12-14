import pickle
import unittest
from itertools import product
from random import Random
from types import SimpleNamespace

from research.effects import Return, advantage
from research.outcome_agent import ACTION, OUTCOME, PARTITIONS, Marks, OutcomeAgent, probability, relative


class TestEventGrouping(unittest.TestCase):
    def test_exactly_one_representative_per_complement(self):
        self.assertEqual(len(set(PARTITIONS)), 8)
        for mask in product((0, 1), repeat=4):
            self.assertNotEqual(mask in PARTITIONS, tuple(1 - z for z in mask) in PARTITIONS)

    def test_one_action_one_outcome_selects_only_one_cell_per_model(self):
        time = SimpleNamespace(events=0)
        m = Marks(time)
        for t, (a, y) in enumerate([(0, 1), (1, 0), (0, 1), (1, 1)]):
            time.events = t * 3
            m.observe(a, y)
            with self.assertRaises(RuntimeError):
                m.observe(a, y)
        time.events += 3
        self.assertEqual(sum(r.wins + r.losses for r in m.cells.values()), 3 * len(m.questions))
        self.assertAlmostEqual(sum(m.weights), 1)
        before = pickle.dumps(m)
        self.assertEqual(m.at(1, 1, 3), m.view)
        m.at(0, 0, 10)
        self.assertEqual(pickle.dumps(m), before)
        self.assertEqual(m.view.previous, 1)
        self.assertEqual(m.view.won, 1)
        self.assertEqual(probability(OUTCOME, (0.33, 0.75)), (0.33, 0.75))
        self.assertEqual(probability(ACTION, (0.33, 0.75)), (0, 1))

    def test_four_policy_solution_and_action_only_reduction(self):
        rng = Random(81)
        for mask in PARTITIONS:
            for _ in range(80):
                rates = tuple((rng.random(), rng.random()) for _ in range(2))
                q = tuple(probability(mask, r) for r in rates)
                d = relative(rates, q)
                v = [max(r + w * d for r, w in zip(row, probs)) for row, probs in zip(rates, q)]
                self.assertAlmostEqual(d, v[1] - v[0], places=8)
                if mask == ACTION:
                    self.assertAlmostEqual(d, advantage([Return(1, 1, *rates)]))
                for i, j in product((0, 1), repeat=2):
                    a, b = q[0][i], 1 - q[1][j]
                    if a + b:
                        stationary = (b * rates[0][i] + a * rates[1][j]) / (a + b)
                        self.assertLessEqual(stationary, v[0] + 1e-9)

    def test_successful_attempt_not_the_same_as_a_failed_attempt(self):
        mask = (0, 1, 0, 0)
        rates = (0.4, 0.45), (0.4, 0.95)
        transitions = tuple(probability(mask, r) for r in rates)
        self.assertEqual(transitions, ((0.4, 0), (0.4, 0)))
        d = relative(rates, transitions)
        self.assertAlmostEqual(d, 0.55 / 1.4)
        self.assertGreater(0.4 + 0.4 * d, 0.45)
        self.assertLess(0.4 + 0.4 * d, 0.95)

    def test_forecast_does_not_invent_an_outcome(self):
        a = OutcomeAgent(2, seed=12)
        x, y = (0, 1), (1, 0)
        for j in range(16):
            a._record(x, j % 2, int(j % 5 == 1), y)
            a._record(y, int(j % 3 == 0), j % 2, x)
        before = pickle.dumps(a)
        for i in range(20):
            offer = a.offer(x, Random(i))
            self.assertIn("last local pair", offer.explain(0))
            if offer.plan is not None:
                self.assertEqual(offer.plan.rates, offer.now)
        self.assertEqual(pickle.dumps(a), before)
        self.assertEqual(a.motion.events, 32)
