import unittest

from eval.scripts.return_price import Total


class TotalTests(unittest.TestCase):
    def test_only_the_completed_trip_supplies_the_sum(self):
        for y in (0, 1):
            for z in (0, 1):
                a = Total(7)
                x = (0, 1)
                first = a.step((*x, 0.5))
                a.learn((1, 1, y))
                self.assertEqual(sum(map(sum, a.sums[x])), 0)
                second = a.step((1, 1, y))
                a.learn((*x, z))
                self.assertEqual(sum(map(sum, a.sums[x])), 1)
                self.assertEqual(a.sums[x][first][y + z], 1)
                self.assertEqual(a.replies[((1, 1), first, y)][second], [z, 1])
                self.assertIsNone(a.previous)

    def test_the_first_scene_only_ages_when_revisited(self):
        a = Total(80)
        for t, x in enumerate([(0, 0), (0, 1), (0, 0)]):
            a.step((*x, 0))
            a.learn((1, 0, 1))
            a.step((1, 0, 1))
            a.learn((0, 0, 1))
            if t == 1:
                self.assertEqual(sum(map(sum, a.sums[(0, 0)])), 1.0)
        self.assertAlmostEqual(sum(map(sum, a.sums[(0, 0)])), 1.95)
