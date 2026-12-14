import unittest

from eval.scripts.revision_blind import TRIALS, LastRead, Tape, display, episode
from research.event_agent import Registers


class RemappingTests(unittest.TestCase):
    def test_only_a_nonadjacent_event_reveals_the_cue_and_switches_are_unannounced(self):
        for i in range(4):
            t = Tape(i, start=1392000)
            r = Registers(3)
            key = r.questions.index(t.key)
            older = None
            jumps = []
            for j, trial in enumerate(t.rounds[:-1]):
                self.assertIn(len(trial.frames) - 2, (1, 2, 3, 4))
                for frame in trial.frames[:-1]:
                    r.observe(frame)
                self.assertEqual(r.read()[key], trial.cue ^ t.hidden_mask)
                r.observe(trial.frames[-1])
                mapping = trial.cue ^ trial.target
                if older is not None and older != mapping:
                    jumps.append(j)
                older = mapping
            self.assertEqual(tuple(jumps), t.cuts)

    def test_the_short_control_cannot_keep_a_marker_through_a_distraction(self):
        r = LastRead(3)
        idx = r.questions.index((0, 1, 2))
        r.observe((1, 0, 1))
        self.assertEqual(r.read()[idx], 1)
        self.assertEqual(r.read((0, 0, 0))[idx], 0)
        r.observe((0, 0, 0))
        self.assertEqual(r.read()[idx], 0)

    def test_no_new_observation_of_the_same_action_is_reused(self):
        tape = Tape(2, start=1392000)
        r = episode(2, tape, "mapped", "informed")
        self.assertLessEqual(r.early + r.late, r.correct)
        self.assertLessEqual(r.correct, TRIALS)
        self.assertLessEqual(r.long_correct, r.long)
        with self.assertRaises(ValueError):
            display([r, r])
        # Trace the actual actor on a tiny prefix. Nothing in its code
        # can read the remaining trials or switch dates.
        tape.rounds = tape.rounds[:9]
        s = episode(2, tape, "null", "events")
        self.assertLessEqual(s.correct, 8)
        self.assertEqual(s.early, 0)
