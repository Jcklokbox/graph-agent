import pickle
import unittest
from itertools import product
from random import Random

from research.season_agent import SeasonAgent, Seasons


class PeriodTests(unittest.TestCase):
    def test_exact_four_cell_posterior_matches_all_segmentations(self):
        observations = [(0, 0, 1), (1, 1, 1), (1, 0, 0), (0, 0, 0), (1, 1, 0), (0, 1, 1)]
        h = 0.125
        m = Seasons(1, renewal=h, limit=None)
        for v, a, y in observations:
            m.observe((v,), a, y)
        totals = [0.0] * 4
        z = 0.0
        for cuts in product((False, True), repeat=len(observations) - 1):
            mass = h ** sum(cuts) * (1 - h) ** (len(cuts) - sum(cuts))
            for cut, (v, a, y) in zip((True, *cuts), observations):
                if cut:
                    cells = [[0.5, 0.5] for _ in range(4)]
                cell = cells[2 * v + a]
                mass *= cell[y] / sum(cell)
                cell[y] += 1
            z += mass
            for j, cell in enumerate(cells):
                totals[j] += mass * (h * 0.5 + (1 - h) * cell[1] / sum(cell))
        for p, q in zip(m.tables[0], totals):
            self.assertAlmostEqual(p, q / z)
        self.assertAlmostEqual(sum(r.mass for r in m.periods[0]), 1.0)

    def test_a_change_at_one_cell_can_reopen_but_not_reward_another(self):
        m = Seasons(2)
        for _ in range(24):
            m.observe((0, None), 0, 1)
            m.observe((1, None), 1, 0)
        self.assertLess(m.tables[0][3], 0.1)
        for _ in range(6):
            m.observe((0, None), 0, 0)
        self.assertLess(m.tables[0][0], 0.25)
        self.assertGreater(m.tables[0][3], 0.35)
        self.assertLessEqual(m.tables[0][3], 0.5)
        self.assertAlmostEqual(m.tables[0][1], 0.5)
        self.assertEqual(len(m.periods[0]), 2)
        self.assertEqual(m.periods[1], ())
        self.assertEqual(m.tables[1], (0.5,) * 4)
        self.assertAlmostEqual(sum(r.mass for r in m.periods[0]), 1.0)

    def test_fixed_and_always_renewed(self):
        fixed, fresh = Seasons(1, renewal=0), Seasons(1, renewal=1)
        for _ in range(8):
            fixed.observe((0,), 0, 1)
            fresh.observe((0,), 0, 1)
        self.assertAlmostEqual(fixed.tables[0][0], 8.5 / 9)
        self.assertEqual(fresh.tables[0], (0.5,) * 4)
        for h, n in [(-0.1, 1), (1.2, 1), (0.2, 0)]:
            with self.assertRaises(ValueError):
                Seasons(1, renewal=h, limit=n)


class RelearningTests(unittest.TestCase):
    def test_shared_previews_do_not_create_or_advance_periods(self):
        a = SeasonAgent(3, seed=12)
        x, y = (0, 0, 1), (1, 0, 1)
        for t in range(8):
            a._record(x, t % 2, t % 3 == 0, y)
            a._record(y, t % 2, t % 3 == 1, x)
        for v in a.places.values():
            self.assertTrue(all(isinstance(table, Seasons) for table in v.stores))
        self.assertIs(a.places[x].stores[1], a.places[y].stores[1])
        before = pickle.dumps(a)
        for t in range(4):
            a.offer(x, Random(t))
            a.offer((1, 1, 0), Random(t))
        self.assertEqual(before, pickle.dumps(a))
