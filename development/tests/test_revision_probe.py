import unittest

from eval.scripts.revision_probe import BRIEF, POST, WORLDS, Fading, display, history


class ForkTests(unittest.TestCase):
    def test_matched_histories_including_noise_and_silence(self):
        for p in ("direct", "thompson", "revise"):
            first = history(1, p, start=1308000)
            self.assertEqual(first, history(1, p, start=1308000))
            self.assertEqual(tuple(r.world for r in first), WORLDS)
            self.assertLess(BRIEF, POST)
            for group in (first[:3], first[3:]):
                self.assertEqual(len({(r.length, r.prior, r.trained) for r in group}), 1)
            for r in first:
                self.assertLessEqual(r.first + r.last, r.correct)
                self.assertLessEqual(r.earned, POST)
            with self.assertRaises(ValueError):
                display(first + first)

    def test_fading_is_by_local_visits_not_pulls(self):
        model = Fading(0)
        model.observe(0, 0)
        self.assertEqual(model.view.rates, (0.25, 0.5))
        model.observe(1, 1)
        self.assertAlmostEqual(model.view.rates[0], 0.5 / 1.95)
        self.assertEqual(model.view.rates[1], 0.75)
