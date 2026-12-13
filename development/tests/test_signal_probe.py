"""Sanity checks of exogenous controls; no aggregate behavioral claim from a seed."""

import unittest
from itertools import product

from eval.scripts.signal_probe import BLOCKS, FRAMES, LENGTH, Scene, episode


class SignalProbeTests(unittest.TestCase):
    def test_assignment_cross_and_hidden_prefixes(self):
        scenes = [Scene(i) for i in range(BLOCKS)]
        keys = {(s.frames, s.paid, s.reverse) for s in scenes}
        self.assertEqual(keys, set(product(FRAMES, (0, 1), (0, 1))))
        scene = Scene(917)
        for t in range(scene.change):
            self.assertEqual(scene.terms("swap", t), scene.terms("stable", t))
            self.assertEqual(scene.terms("appear", t), scene.terms("absent", t))
        for t in range(scene.change, LENGTH):
            self.assertNotEqual(scene.terms("swap", t), scene.terms("stable", t))

    def test_purchase_advantage_cannot_be_read_off_accuracy_in_price_control(self):
        scene = Scene(917)
        differences = set()
        for t in range(LENGTH):
            free, accuracy, _ = scene.terms("price", t)
            self.assertEqual(accuracy, 0.8)
            differences.add(round(accuracy - free, 2))
        self.assertEqual(differences, {0.25, -0.15})

    def test_saved_earnings_and_matched_reference_include_all_training(self):
        scene = Scene(917)
        rec, actions, rewards = episode(scene, "absent", "shared")
        self.assertEqual(len(actions), 2 * LENGTH)
        self.assertEqual(len(rewards), 2 * LENGTH)
        self.assertEqual(rec.earned, sum(rewards))
        self.assertEqual(rec.purchases, actions[::2].count(scene.paid))
        self.assertAlmostEqual(rec.matched, 1.2 * LENGTH - 0.2 * rec.purchases)
        self.assertEqual(rec.bought_good, 0)
