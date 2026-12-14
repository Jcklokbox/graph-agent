import unittest

from eval.scripts.revision_stress import POLICIES, Tape, display, trial


class SimultaneousTests(unittest.TestCase):
    def test_short_prefix_uses_current_and_delayed_goals_in_the_same_agent(self):
        tape = Tape(7, start=1621000)
        tape.rounds = tape.rounds[:7]
        size = sum(len(r.frames) for r in tape.rounds[:-1])
        for p in POLICIES:
            r = trial(7, tape, p)
            self.assertEqual(r.steps, size)
            self.assertEqual(r.direct, r.steps - 12)
            self.assertLessEqual(r.delayed, 6)
            self.assertEqual(r.first, 0)
            with self.assertRaises(ValueError):
                display([r, r])
