import unittest

from eval.scripts.life_predict import GAPS, LOCAL, STEP, VISITS, WORLDS, Discount, run, stream


class TestGaps(unittest.TestCase):
    def test_matched_opportunities_and_no_action_feedback(self):
        cases = [list(stream(0, w)) for w in WORLDS]
        self.assertEqual(len(cases[0]), VISITS)
        self.assertTrue(all([r[:3] for r in case] == [r[:3] for r in cases[0]] for case in cases))
        self.assertNotEqual(cases[0], cases[1])
        seq = [g for g, _, _, _ in cases[0]]
        self.assertAlmostEqual(1 - sum((1 - STEP) ** g for g in seq) / VISITS, LOCAL)
        for i in range(0, VISITS, len(GAPS)):
            batch = cases[0][i : i + len(GAPS)]
            for j in (0, 1):
                self.assertEqual(sorted(r[j] for r in batch), sorted(GAPS))

    def test_discount_charges_only_the_chosen_bit_after_the_gap(self):
        a, b = Discount(True, 0.2), Discount(False, 0.2)
        for d in (a, b):
            d.observe(1, 1, 1, False)
            d.observe(3, 1, 0, True)
            self.assertEqual(d.rows[0], (0, 0))
        self.assertAlmostEqual(a.loss, ((0.8 + 0.5) / 1.8) ** 2)
        self.assertAlmostEqual(b.loss, ((0.8**3 + 0.5) / (1 + 0.8**3)) ** 2)

    def test_hindsight_includes_the_online_baseline(self):
        r = run(0, "noisy", start=2200000)
        self.assertLessEqual(r.best_decay, r.fade)
        self.assertLessEqual(r.long, r.short)
        self.assertTrue(0 <= r.visit_mass <= 1)
