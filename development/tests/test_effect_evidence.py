import pickle
import unittest

from research.effect_agent import EffectAgent
from research.outcome_agent import OutcomeAgent


class TestLocalEvidence(unittest.TestCase):
    def train(self, cls):
        agent = cls(2, seed=3)
        here, there = (0, 0), (1, 0)
        self.assertEqual(agent.local_evidence(here), "No visits")
        for u, y in [(0, 1), (0, 1), (1, 0), (1, 1)]:
            agent._record(here, u, y, there)
            agent._record(there, 1 - u, 1 - y, here)
        before = pickle.dumps(agent)
        report = agent.local_evidence(here)
        self.assertEqual(pickle.dumps(agent), before)
        self.assertIn("Visits 4", report)
        return report

    def test_action_and_gap_keep_empty_comparisons_visible(self):
        report = self.train(EffectAgent)
        self.assertIn("gap bin 1: 1/1, 0/0", report)
        self.assertIn("gap bin 1: 0/1, 1/1", report)

    def test_grouping_counts_summarize_the_same_three_rewards(self):
        report = self.train(OutcomeAgent)
        self.assertIn("no history\n  group 0: 1/1, 1/2", report)
        self.assertIn("elapsed group\n  group 1: 1/1, 1/2", report)
        self.assertIn(
            "previous (action, outcome) in ((1, 0), (1, 1))\n  group 0: 1/1, 0/1\n  group 1: 0/0, 1/1", report
        )
