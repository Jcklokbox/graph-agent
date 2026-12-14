import unittest
from random import Random

from eval.scripts.effect_trap import RATES, choose, prefix


class TestSticky(unittest.TestCase):
    def test_matched_histories_cover_all_pairs_and_end_in_B(self):
        for a in (0, 1):
            m = prefix(RATES["trap"], a, [0.50] * 257, 64)
            self.assertEqual(m.previous, 1 - a)
            self.assertEqual(m.visits, 257)
            for evidence in m.actions:
                self.assertEqual(
                    evidence.cells[(0, None, None)].wins + evidence.cells[(0, None, None)].losses, 128
                )
                for previous in (0, 1):
                    cell = evidence.cells[1, previous, None]
                    self.assertEqual(cell.wins + cell.losses, 64)

    def test_fixed_gap_policy_agrees_with_three_sampled_cycles(self):
        for kind in RATES:
            for a in (0, 1):
                m = prefix(RATES[kind], a, [0.5] * 33, 8)
                for i in range(32):
                    self.assertEqual(choose(m, "cycles", Random(i)), choose(m, "carry", Random(i)))
