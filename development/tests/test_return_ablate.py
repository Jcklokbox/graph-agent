import unittest

from eval.scripts.return_ablate import LastStep, Tape, unrelated


class AblationTests(unittest.TestCase):
    def test_only_the_delayed_target_changes(self):
        tape = Tape(0, start=2053000)
        new = unrelated(tape)
        self.assertEqual(new.cuts, tape.cuts)
        self.assertTrue(any(x.target != y.target for x, y in zip(tape.rounds, new.rounds)))
        for x, y in zip(tape.rounds, new.rounds, strict=True):
            self.assertEqual((x.frames, x.coins, x.cue), (y.frames, y.coins, y.cue))
            self.assertEqual(x.unrelated, y.target)

    def test_last_step_cannot_recall_an_older_event(self):
        a = LastStep(3)
        k = a.book.questions.index((0, 1, 2))
        a.book.observe((1, 1, 0))
        self.assertEqual(a.book.read()[k], 0)
        a.book.observe((0, 1, 1))
        self.assertEqual(a.book.read()[k], 1)  # latest value, even without the old marker
