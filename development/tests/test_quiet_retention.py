import unittest

from eval.scripts.link_revision import episode
from research.signal_agent import SignalAgent


class RouteCompatibility(unittest.TestCase):
    def test_injecting_the_same_actor_keeps_decisions_and_realized_rewards(self):
        def old(seed):
            return SignalAgent(2, seed, linked=True, revise_links=True)

        self.assertEqual(episode(4, "revise", "noisy-turn"), episode(4, "revise", "noisy-turn", factory=old))
