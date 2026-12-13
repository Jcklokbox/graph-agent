"""An analytic value of evidence must agree with actually branching both ways."""

import unittest
from fractions import Fraction
from itertools import product
from math import exp

import numpy as np
from research.distinctions import Attempt
from research.inquiry import forecast


class Inquiry(unittest.TestCase):
    def test_one_unseen_pair_may_share_the_same_payoff(self):
        f = forecast([], [()])
        self.assertAlmostEqual(f.log_evidence, 0)
        np.testing.assert_allclose(f.mean, [[0.5, 0.5]])
        np.testing.assert_allclose(f.joint[0, 0], [[0.375, 0.3125]])
        np.testing.assert_allclose(f.after(0, 0, 1), [[0.75, 0.625]])
        np.testing.assert_allclose(f.after(0, 0, 0), [[0.25, 0.375]])
        np.testing.assert_allclose(f.gains(), [[1 / 16, 1 / 16]])

    def test_exact_prior_over_six_hand_enumerated_models(self):
        # Four trial types: (x,a) = 00, 01, 10, 11. Equal group indices
        # mean one common unknown payoff. Either stop or ask the only bit.
        models = [
            (Fraction(1, 4), (0, 0, 0, 0)),
            (Fraction(1, 4), (0, 1, 0, 1)),
            (Fraction(1, 8), (0, 0, 2, 2)),
            (Fraction(1, 8), (0, 1, 2, 2)),
            (Fraction(1, 8), (0, 0, 2, 3)),
            (Fraction(1, 8), (0, 1, 2, 3)),
        ]
        observed = [(0, 1), (1, 0), (2, 1), (0, 1), (3, 1)]

        def evidence(*extra):
            result = 0
            for prior, groups in models:
                weight = prior
                counts = [[1, 1] for _ in range(4)]
                for trial, reward in [*observed, *extra]:
                    row = counts[groups[trial]]
                    weight *= Fraction(row[reward], sum(row))
                    row[reward] += 2
                result += weight
            return result

        history = [Attempt((t // 2,), t % 2, r, ()) for t, r in observed]
        f = forecast(history, [(0,), (1,)], depth=1)
        normalizer = evidence()
        self.assertAlmostEqual(exp(f.log_evidence), float(normalizer))
        for i, j in product(range(4), repeat=2):
            self.assertAlmostEqual(f.mean.flat[i], float(evidence((i, 1)) / normalizer))
            self.assertAlmostEqual(f.joint.reshape(4, 4)[i, j], float(evidence((i, 1), (j, 1)) / normalizer))

    def test_conditioning_equals_refitting_after_each_possible_result(self):
        # Include unvisited branches. Their prior probability must not depend
        # on whether an answer has been seen there yet.
        cases = tuple(product((0, 1), repeat=3))
        history = tuple(
            Attempt(cases[i], a, r, ())
            for i, a, r in ((0, 0, 1), (2, 1, 1), (3, 1, 0), (1, 1, 1), (2, 1, 0), (1, 0, 0))
        )
        f = forecast(history, cases)
        np.testing.assert_allclose(f.joint, f.joint.transpose(2, 3, 0, 1))
        before = f.mean.max(axis=1).mean()
        for i, a in product(range(len(cases)), (0, 1)):
            new_value = 0
            for r in (0, 1):
                event = Attempt(cases[i], a, r, ())
                other = forecast((*history, event), cases)
                chance = exp(other.log_evidence - f.log_evidence)
                self.assertAlmostEqual(chance, f.mean[i, a] if r else 1 - f.mean[i, a])
                np.testing.assert_allclose(f.after(i, a, r), other.mean, atol=1e-12)
                new_value += chance * other.mean.max(axis=1).mean()
            self.assertAlmostEqual(new_value - before, f.gains()[i, a])
        self.assertEqual(len(history), 6)

    def test_uncertainty_can_be_irrelevant_to_the_action(self):
        history = [Attempt((), a, int(a == 0), ()) for _ in range(10) for a in (0, 1)]
        f = forecast(history, [()])
        self.assertGreater(f.joint[0, 0, 0, 0] - f.mean[0, 0] ** 2, 0)
        for a, r in product((0, 1), repeat=2):
            self.assertGreater(*f.after(0, a, r)[0])
        np.testing.assert_allclose(f.gains(), 0, atol=1e-12)

    def test_invalid_queries(self):
        for history, cases in (([], []), ([], [(1, 2)]), ([Attempt((0,), 2, 0, ())], [(0,)])):
            with self.assertRaises(ValueError):
                forecast(history, cases)
        with self.assertRaises(ValueError):
            forecast([], [(0,)]).after(0, 0, 2)
