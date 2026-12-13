"""What the learner can and cannot tell apart on the held-out combination test."""

import unittest
from collections import Counter

from eval.scripts.distinction_probe import BLOCKS, CHANGE, END, TEST, TRAIN, Episode, Scene, vote


class Protocol(unittest.TestCase):
    def test_whole_vectors_are_new_but_every_signal_pattern_is_familiar(self):
        layouts = Counter()
        for i in range(BLOCKS):
            scene = Scene(i)
            layouts[scene.door, scene.order[0]] += 1
            self.assertEqual(len(scene.train), END)
            self.assertEqual(Counter(scene.train), Counter({row: 6 for row in TRAIN}))
            held_out = {scene.observation(row, 0)[:-1] for row in TEST}
            observed = {scene.observation(row, 0)[:-1] for row in scene.train}
            self.assertFalse(held_out & observed)
            self.assertEqual(len(held_out | observed), 64)
        self.assertEqual(len(layouts), 12)
        self.assertEqual(set(layouts.values()), {BLOCKS // 12})
        self.assertEqual(Counter(row[:3] for row in TRAIN), Counter(row[:3] for row in TEST))
        self.assertTrue(all(len({r[:3] for r in TEST[i : i + 4]}) == 1 for i in range(0, 32, 4)))

    def test_no_single_sensor_predicts_the_relation_even_given_rearrangement(self):
        for i in range(BLOCKS):
            scene = Scene(i)
            for j in range(6):
                pairs = Counter((scene.observation(r, 0)[j], scene.best("relation", r, 0)) for r in TRAIN)
                self.assertEqual(len(pairs), 4)
                self.assertEqual(set(pairs.values()), {8})

    def test_noise_and_pre_change_information_patterns(self):
        scene = Scene(11)
        for t in range(END):
            self.assertEqual(scene.payoff("noise", t, 0), scene.payoff("noise", t, 1))
            for a in range(2):
                same = scene.payoff("constant", t, a) == scene.payoff("reversal", t, a)
                self.assertEqual(same, t < CHANGE)

    def test_chance_and_invariance_are_different_claims(self):
        self.assertEqual(vote((0.3, 0.3 + 1e-14)), ".")
        self.assertEqual(vote((0.7, 0.6)), "0")
        target = "00001111" * 4

        def row(answer):
            return Episode(1, "tree", "relation", 0, 0, answer, target, 0.25)

        self.assertTrue(row(target).passed)
        self.assertFalse(row(target).nuisance)
        self.assertTrue(row("." + target[1:]).nuisance)
        self.assertFalse(row("." * 32).passed)
        self.assertFalse(row("." * 32).nuisance)
