import unittest

from eval.scripts.quiet_probe import Cells, N, check_silence, scene_for
from eval.scripts.signal_probe import FRAMES, LENGTH


class QuietProbeTests(unittest.TestCase):
    def test_fresh_layouts_are_balanced(self):
        scenes = [scene_for(i) for i in range(N)]
        self.assertEqual(len({s.seed for s in scenes}), N)
        self.assertEqual({s.frames for s in scenes}, set(FRAMES))
        for a in range(2):
            for r in range(2):
                self.assertEqual(sum((s.paid, s.reverse) == (a, r) for s in scenes), N // 4)

    def test_silence_check_catches_a_change_after_the_nominal_cut(self):
        s = scene_for(0)
        free = [1 - s.paid] * (2 * LENGTH)
        reward = [0] * len(free)
        other = free.copy()
        check_silence(s, (None, free, reward), (None, other, reward))
        other[-1] = s.paid
        with self.assertRaises(AssertionError):
            check_silence(s, (None, free, reward), (None, other, reward))

    def test_independent_cell_control_counts_only_that_action_and_outcome(self):
        c = Cells()
        c.observe(1, 0.1, True, 0, 1, 1)
        c.observe(3, 0.1, True, 0, 1, 0)
        m = c.forecast(4, 0.1, True)
        self.assertEqual(m.mean, m.rates)
        self.assertAlmostEqual(m.mean[1], (0.9**3 + 0.5) / (0.9**3 + 0.9 + 1))
        self.assertEqual((m.mean[0], m.mean[2], m.mean[3]), (0.5, 0.5, 0.5))
