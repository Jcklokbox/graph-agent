"""An extra question is not evidence that its answer can be known."""

import unittest
from itertools import product
from random import Random

from eval.scripts.quiet_interactions import TRAIN, Challenge, N
from research.origin_agent import OriginAgent, Origins


class PairTests(unittest.TestCase):
    def test_pair_mass_is_bounded_and_label_symmetric(self):
        for size in (2, 4, 8):
            learner = Origins(size, pairs=True)
            self.assertEqual(len(learner.pairs), size * (size - 1) // 2)
            self.assertAlmostEqual(learner.weights[0], 0.5)
            self.assertAlmostEqual(sum(learner.weights[1 : size + 1]), 0.25)
            self.assertAlmostEqual(sum(learner.weights[size + 1 :]), 0.25)
        with self.assertRaises(ValueError):
            OriginAgent(4, exact=True, pairs=True)
        with self.assertRaises(ValueError):
            OriginAgent(1, pairs=True)

    def test_coincident_training_bits_do_not_receive_distinct_credit(self):
        # Both bits agree on every observation. An arbitrary tie-break
        # must not be reported as evidence for one of them.
        for pairs in (False, True):
            memory = Origins(3, pairs=pairs)
            stream = list(product((0, 1), repeat=4)) * 6
            Random(9).shuffle(stream)
            for t, (c, e, s, a) in enumerate(stream, 1):
                memory.observe((c, c, e), t, 0.005, True, s, a, int(a == s ^ c))
            self.assertEqual(memory.weights[1], memory.weights[2])
            first = memory.forecast((0, 1, 1), t + 1, 0.005, True)
            second = memory.forecast((1, 0, 1), t + 1, 0.005, True)
            for x, y in zip(first.mean, second.mean):
                self.assertAlmostEqual(x, y)

    def test_all_pair_candidates_see_only_chosen_outcomes(self):
        memory = Origins(4, pairs=True)
        for t, x in enumerate(product((0, 1), repeat=4), 1):
            memory.observe(x, t, 0.01, True, t % 2, 0, x[2])
        for i in range(len(memory.weights)):
            group = [law for (j, key), law in memory.paths.items() if i == j]
            self.assertEqual(sum(r.count for r in group), 16)
            self.assertEqual(sum(r.actions[1].wins + r.actions[1].losses for r in group), 0)

    def test_alias_worlds_are_impossible_to_separate_in_training(self):
        for i in range(N):
            t = Challenge(i, aliases=True)
            for k, trial in enumerate(t.trials[:-1]):
                left = t.polarity("left", trial.source)
                right = t.polarity("right", trial.source)
                self.assertEqual(left == right, k < TRAIN)
