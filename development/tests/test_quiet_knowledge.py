import pickle
import unittest

from eval.scripts.quiet_knowledge import measure, rates
from eval.scripts.quiet_probe import actor


class ReadoutTests(unittest.TestCase):
    def test_polarity_and_control_distinguish_accuracy_from_a_useful_answer(self):
        exact = (1, 0, 0, 1)
        self.assertEqual(measure(exact, 0, True), (0, 1, 0.5))
        self.assertEqual(measure(exact, 1, True), (1, 0, 0.5))
        self.assertEqual(measure(exact, 1, False), (0.25, 0.5, 0.5))
        self.assertEqual(measure((0, 0, 1, 1), 0, True), (0.5, 0.5, 0))
        self.assertEqual(measure((0.5,) * 4, 0, False), (0, 0.5, 0))

    def test_inspection_is_read_only_even_at_an_unvisited_place(self):
        for name in ("previous", "revisit", "cells"):
            a = actor(2, 45, name)
            a.step((0, 0, 0.5))
            a.learn((1, 0, 1))
            old = pickle.dumps(a)
            self.assertEqual(rates(a, (1, 1), 1), (0.5,) * 4)
            self.assertEqual(pickle.dumps(a), old)
