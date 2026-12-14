import unittest

from eval.scripts.quiet_simple import CountActor, Counts
from research.origin_agent import OriginAgent
from research.response_agent import Responses


class CounterAblation(unittest.TestCase):
    def test_source_questions_receive_prequential_likelihood_not_a_post_update_fit(self):
        for discount in (0.0, 0.005):
            cells = Counts()
            for visit in range(1, 13):
                s, b, y = visit % 2, visit // 2 % 2, visit // 4 % 2
                old = cells.forecast(visit, discount, True).mean[2 * s + b]
                observed = cells.observe(visit, discount, True, s, b, y)
                self.assertAlmostEqual(observed, old if y else 1 - old)

    def test_no_counter_control_modifies_the_pair_agents_ordinary_predictor(self):
        for kind, expected in [(CountActor, Counts), (OriginAgent, Responses)]:
            agent = kind(3, seed=8, pairs=True)
            x = (0, 0, 1, 0.5)
            for i in range(8):
                agent.step(x)
                x = (0, i % 2, 1, i % 2)
                agent.learn(x)
            for memory in agent.laws.values():
                self.assertEqual(len(memory.weights), 7)
                self.assertTrue(all(type(m) is expected for m in memory.paths.values()))
            self.assertTrue(agent.last_decision.explain())
