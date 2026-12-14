import unittest

from eval.scripts.effect_cross import GAPS, LENGTH, block, schedule


class TestIdentification(unittest.TestCase):
    def test_confounded_prefix_is_literally_the_same(self):
        for i in range(4):
            t = schedule(i, start=2700000)
            a, b = (list(t.stream(k)) for k in ("use", "gap"))
            self.assertEqual(a[: LENGTH + 1], b[: LENGTH + 1])
            self.assertEqual([x[:2] for x in a], [x[:2] for x in b])
            self.assertEqual(set(t.gaps), set(GAPS))
            for j in range(LENGTH):
                self.assertEqual(t.gaps[j] == GAPS[1], t.choices[j] != t.target)
            rows = {(r.kind, r.phase): r for r in block(i, start=2700000)}
            x, y = (rows[k, "linked"] for k in ("use", "gap"))
            self.assertEqual((x.choice, x.clock), (y.choice, y.clock))
            self.assertAlmostEqual(x.choice, x.clock)
            self.assertAlmostEqual(x.uses, x.pauses)
