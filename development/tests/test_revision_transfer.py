import unittest

from eval.scripts.revision_blind import episode
from eval.scripts.revision_transfer import informed, scene


class TransferTests(unittest.TestCase):
    def test_only_the_target_changes_on_matching_choice_frames(self):
        for i in range(3):
            common = scene(i, "common", 1406700)
            opposite = scene(i, "opposite", 1406700)
            self.assertEqual(common.cuts, opposite.cuts)
            for x, y in zip(common.rounds, opposite.rounds):
                self.assertEqual(x.frames, y.frames)
                self.assertEqual(x.coins, y.coins)
                self.assertEqual(x.target ^ y.target, x.frames[-1][common.key[2]])

    def test_pooled_informed_foil_matches_the_original(self):
        tape = scene(2, "common", 1406700)
        base = episode(2, tape, "mapped", "informed")
        x = informed(2, "common", "informed", tape)
        self.assertEqual(
            (x.reward, x.correct, x.early, x.late), (base.reward, base.correct, base.early, base.late)
        )
