import unittest
from dataclasses import replace

from eval.scripts.life_confirm import AllValue, NoValue
from eval.scripts.return_scale import every_step
from research.life_agent import SeparateAgent


class TestMatchedOffers(unittest.TestCase):
    def test_only_the_priced_opportunity_changes_on_a_common_prefix(self):
        agents = [k(2, seed=5) for k in (SeparateAgent, AllValue, NoValue)]
        x, y = (0, 0), (1, 0)
        # Three visits with positive information value for both options.
        for u, won in ((0, 0), (1, 0), (0, 1)):
            for agent in agents:
                agent._record(x, u, won, y)
                agent._record(y, 1, u, x)
        offer, all_steps, none = (m.offer(x) for m in agents)
        self.assertEqual(replace(offer, returns=0.0), none)
        self.assertEqual(replace(offer, returns=every_step(0.98, 6)), all_steps)
        self.assertEqual(none.scores, offer.base)
        self.assertNotEqual(*offer.returns)
        for a in range(2):
            self.assertGreater(offer.credit[a], 0)
            self.assertLess(offer.credit[a], all_steps.credit[a])
