"""Literal replay vs the shared prefix shortcut."""

from statistics import fmean
from unittest import TestCase

from revisit.quiet import TURN_COUNT, Quiet, first, policy, sweep


class Sweep(TestCase):
    def test_shared_prefix_matches_separate_lives(self):
        # Not one of the registered cases.
        case = Quiet(0.71, 0.24, 0, True)
        dates = (81, 82, 83, 110, 314, 383)
        for name in ("candidate", "period16", "no-clock", "linked"):
            make = policy(name)
            measured = sweep(case, make, dates)
            tapes = [case.run(make, t) for t in dates]
            actual = fmean(fmean(y) for a, y, d in tapes)
            last = fmean(fmean(a[-12:]) for a, y, d in tapes)
            wait = fmean(first(a, 0, t) - t for (a, y, d), t in zip(tapes, dates, strict=True))
            self.assertAlmostEqual(measured["improved"], 100 * actual)
            self.assertAlmostEqual(measured["finish"], 100 * last)
            self.assertAlmostEqual(measured["latency"], wait)

    def test_never_probed_is_not_zero_wait(self):
        class Fixed:
            def __init__(self, seed):
                pass

            def step(self, x):
                return 1

            def learn(self, y):
                pass

        result = sweep(Quiet(0.72, 0.29, 1, False), Fixed, (5, 6, 7))
        self.assertEqual(result["actual_test"], 0)
        self.assertEqual(result["strict_test"], 0)
        self.assertEqual(result["longest"], TURN_COUNT - 5)
        self.assertEqual(result["latency"], TURN_COUNT - 6)
        self.assertEqual(result["finish"], 0)
