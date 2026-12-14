import unittest

from eval.scripts.effect_local import Local
from eval.scripts.effect_shadow import branch, contrast, visit


class TestShadow(unittest.TestCase):
    def test_playback_replaces_last_action_with_recording(self):
        who = Local(2, "carry")

        def zero(at):
            who.time.events = at
            return 0

        who.choose = zero
        who.model.previous = 0
        who.model.last = 0
        self.assertEqual(visit(who, 0, (3, 0.75), 1), (0, 1))
        self.assertEqual(visit(who, 0, (6, 0.75), 0), (0, 0))
        who.model.previous = 1
        self.assertEqual(visit(who, 0, (9, 0.75), 0), (0, 0))
        who.model.previous = 1
        self.assertEqual(visit(who, 0, (12, 0.75)), (0, 1))

    def test_horizon_ablation_keeps_original_prefix(self):
        source = Local(7, "carry")
        for j in range(40):
            visit(source, 1, (3 * j, 0.6))
        before = contrast(source.model, 1)
        for p in ("now", "next", "carry"):
            child = branch(source, 8, p)
            self.assertEqual(contrast(child.model, 1), before)
            self.assertEqual(child.model.previous, source.model.previous)
            self.assertEqual(child.model.visits, 40)
            visit(child, 1, (120, 0.5))
        self.assertEqual(source.model.visits, 40)
        self.assertEqual(contrast(source.model, 1), before)
        self.assertEqual(contrast(branch(source, 8, "flat").model, 1), 0)
