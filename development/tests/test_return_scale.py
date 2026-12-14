import unittest

from eval.scripts.return_scale import EveryStep
from research.season_agent import SeasonAgent


class ClockTests(unittest.TestCase):
    def test_equal_with_one_site_but_not_when_the_scene_is_rare(self):
        local = SeasonAgent(2)
        global_clock = EveryStep(2)
        x, y = (0, 0), (1, 0)
        for t in range(60):
            self.assertAlmostEqual(local.repeats(x), global_clock.repeats(x))
            for agent in (local, global_clock):
                agent._record(x, t % 2, t % 3 == 0, x)
        self.assertEqual(local.repeats(y), 0)
        self.assertGreater(global_clock.repeats(y), 30)
        for agent in (local, global_clock):
            agent._record(y, 1, 1, x)
        self.assertEqual(local.offer(y).current, global_clock.offer(y).current)
        self.assertEqual(local.offer(y).base, global_clock.offer(y).base)
        self.assertAlmostEqual(local.repeats(y), 0.98)
        self.assertGreater(global_clock.repeats(y), local.repeats(y))
