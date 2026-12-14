import unittest
from dataclasses import replace
from random import Random

from eval.scripts.quiet_probe import scene_for
from eval.scripts.revision_contrast import ImaginePaths
from eval.scripts.revision_quiet import START, N
from research.event_agent import EventAgent


class PreviewTests(unittest.TestCase):
    def test_only_the_selected_preview_changes_for_identical_experience(self):
        actual = EventAgent(2, 4, share=True)
        other = ImaginePaths(2, 4, share=True)
        x, y = (0, 0), (1, 0)
        for t in range(20):
            for agent in (actual, other):
                agent._record(x, t % 2, t % 3 == 0, y)
                agent._record(y, 1, t % 4 == 0, x)
        self.assertEqual(actual.offer(x), other.offer(x))
        changed = False
        for seed in range(24):
            left, right = Random(seed), Random(seed)
            a, b = actual.offer(x, left), other.offer(x, right)
            self.assertEqual(a.current, b.current)
            self.assertEqual(left.getstate(), right.getstate())
            for u, v in zip(a.options, b.options, strict=True):
                for before, after in zip(u.replies, v.replies, strict=True):
                    f, g = before.forecast, after.forecast
                    self.assertEqual(g, replace(f, selected=0))
                    self.assertEqual(g.rates, f.path.rates)
                    changed |= f.rates != g.rates
        self.assertTrue(changed)

    def test_each_scene_assignment_occurs_once_in_the_paired_probe(self):
        scenes = [scene_for(i, START) for i in range(N)]
        self.assertEqual(len({s.frames for s in scenes}), 24)
        self.assertEqual({(s.paid, s.reverse) for s in scenes}, {(0, 0), (0, 1), (1, 0), (1, 1)})
