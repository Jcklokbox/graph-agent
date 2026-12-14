import pickle
import unittest
from random import Random

from research.return_agent import GRID, PRIOR, Drift, ReturnAgent, consider, mean


class TrialTests(unittest.TestCase):
    def test_explicit_conditioning_on_both_possible_outcomes(self):
        for history in ((), (1,), (0, 0, 1, 0), (1, 0, 1, 1, 1)):
            model = Drift(0)
            for y in history:
                model.observe(0, y)
            weights = model.mass[0]
            alternatives = []
            for won in (0, 1):
                likelihood = [w * (r if won else 1 - r) for w, r in zip(weights, GRID)]
                probability = sum(likelihood)
                rate = sum(p * r for p, r in zip(likelihood, GRID)) / probability
                alternatives.append((probability, 0.4 + 1.2 * rate))
            for rival in (0.1, 0.65, 0.88, 1.05, 1.3, 1.9):
                t = consider(weights, (0.4, 1.2), rival)
                self.assertAlmostEqual(t.after_loss, alternatives[0][1])
                self.assertAlmostEqual(t.after_win, alternatives[1][1])
                self.assertAlmostEqual(t.before, sum(p * v for p, v in alternatives))
                best = sum(p * max(v, rival) for p, v in alternatives)
                self.assertAlmostEqual(t.gain, best - max(t.before, rival))

    def test_an_uncertain_reward_need_not_change_the_choice(self):
        self.assertAlmostEqual(mean(PRIOR), 0.5)
        self.assertEqual(consider(PRIOR, (0, 1), 0.8).gain, 0)
        self.assertEqual(consider(PRIOR, (1, 0), 1).gain, 0)
        self.assertAlmostEqual(consider(PRIOR, (0, 1), 0.5).gain, 0.125)

    def test_drift_ages_the_unchosen_action_but_does_not_assign_it_a_win(self):
        model = Drift(0.2)
        model.observe(0, 0)
        self.assertLess(model.view.rates[0], 0.5)
        left = model.mass[0]
        model.observe(1, 1)
        for actual, old in zip(model.mass[0], left):
            self.assertAlmostEqual(actual, 0.8 * old + 0.2 / len(GRID))
        self.assertLess(model.view.rates[0], 0.5)
        self.assertGreater(model.view.rates[1], 0.5)
        self.assertEqual(model.view.visits, 2)
        for h in (-0.1, 1.1):
            with self.assertRaises(ValueError):
                Drift(h)


class ReturnTests(unittest.TestCase):
    def test_discounted_visits_not_inquiries_supply_the_repetitions(self):
        agent = ReturnAgent(2, retention=0.75)
        x, y = (0, 1), (1, 0)
        record = []
        self.assertEqual(agent.offer(x).credit, (0.0, 0.0))
        for index, u in enumerate([x, x, y, y, x, y, x, y, y]):
            agent._record(u, index % 2, index % 3 == 0, y)
            record.append(u)
            for v in (x, y):
                expected = sum(0.75**age for age, z in enumerate(reversed(record), 1) if z == v)
                self.assertAlmostEqual(agent.repeats(v), expected)
        before = pickle.dumps(agent)
        for i in range(8):
            agent.offer(x, Random(i))
            agent.offer((1, 1), Random(i))
        self.assertEqual(pickle.dumps(agent), before)
        with self.assertRaises(ValueError):
            ReturnAgent(2, retention=1.0)

    def test_same_sensory_history_keeps_learning_identical_without_credit(self):
        a, b = ReturnAgent(2, seed=3), ReturnAgent(2, seed=3, retention=0.0)
        x = (0, 0)
        changed = False
        for i in range(36):
            d, f = a.offer(x, Random(i)), b.offer(x, Random(i))
            self.assertEqual(d.current, f.current)
            self.assertEqual(d.options, f.options)
            self.assertEqual(d.base, f.scores)
            self.assertEqual(f.credit, (0.0, 0.0))
            changed |= d.scores != f.scores
            report = d.explain(1)
            for learner in (a, b):
                learner._record(x, i % 2, int(i % 3 == 0), x)
            self.assertEqual(report, d.explain(1))
        self.assertTrue(changed)
        self.assertEqual(a.motion.events, 36)
        self.assertEqual(a.places[x].ordinary.view.visits, 36)
