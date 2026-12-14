import unittest

from eval.scripts.life_private import WORLDS, observations, run


class TestInterference(unittest.TestCase):
    def test_only_the_other_reward_changes(self):
        a, b = [list(observations(91, "visit", 0.15, w)) for w in WORLDS]
        self.assertNotEqual(a, b)
        self.assertEqual([x[:2] for x in a], [x[:2] for x in b])
        self.assertEqual([x for x in a if x[1]], [x for x in b if x[1]])

    def test_separate_predictions_do_not_move_with_the_other_reward(self):
        a, b = [run(7, "step", 0.15, w, start=2200000) for w in WORLDS]
        self.assertEqual(a.target_n, b.target_n)
        self.assertEqual(a.separate_target, b.separate_target)
        self.assertEqual(a.target_uses, b.target_uses)
        self.assertNotEqual(a.common_target, b.common_target)
