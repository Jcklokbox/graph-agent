import unittest

from eval.scripts.effect_minimum import Plain
from research.outcome_agent import NONE


class TestOnlyUncontrolled(unittest.TestCase):
    def test_retains_clock_and_visits_but_not_action_offset(self):
        agent = Plain(2, seed=5)
        x = (1, 1, 0.5)
        for t in range(25):
            agent.step(x)
            self.assertEqual(agent.last_decision.offer.difference, 0)
            x = (1, 1, t % 2)
            agent.learn(x)
        mem = agent.places[(1, 1)].ordinary
        self.assertEqual(mem.questions, (NONE,))
        self.assertEqual(mem.weights, (1.0,))
        self.assertEqual(mem.process.view.visits, 24)
        self.assertEqual(mem.process.renewal, 0.02)
