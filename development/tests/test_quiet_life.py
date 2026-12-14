import unittest

from eval.scripts.quiet_life import CUT, TRIPS, Life, N, episode


class LifeTests(unittest.TestCase):
    def test_schedule_is_external_and_all_phase_transitions_occur(self):
        for i in range(N):
            t = Life(i)
            prior = {v.origin for v in t.visits[: CUT["cue"]] if v.role == "cue"}
            later = {v.origin for v in t.visits[CUT["cue"] : -1] if v.role == "cue"}
            self.assertEqual((len(prior), len(later)), (6, 2))
            self.assertFalse(prior & later)
            others = {v.origin for v in t.visits if v.role != "cue"}
            self.assertEqual(len(others), 3)
            self.assertFalse((prior | later) & others)
            self.assertFalse((prior | later | others) & {t.map.junction, t.rich, t.poor, t.blind})
            for role, cut in CUT.items():
                self.assertTrue(any(v.role == role for v in t.visits[:cut]))
                self.assertTrue(any(v.role == role for v in t.visits[cut:-1]))

    def test_all_encounters_include_real_training_and_one_step_payoffs(self):
        t = Life(7, start=888000)
        data = episode(7, t, "previous")
        self.assertEqual(sum(r.visits for r in data), TRIPS)
        for r in data:
            self.assertLessEqual(r.selected, r.visits)
            self.assertLessEqual(r.successes, r.selected)
            if r.role == "direct":
                self.assertLessEqual(r.earned, r.visits)
            if r.role == "route":
                self.assertEqual(r.earned, r.selected)
