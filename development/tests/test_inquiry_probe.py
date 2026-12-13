"""Future return, conditioning and action-matched randomisation are distinct operations."""

import unittest
from itertools import product

import numpy as np
from eval.scripts.inquiry_probe import (
    CASES,
    MENUS,
    POLICIES,
    WORLDS,
    alias_case,
    alias_readouts,
    allocation,
    conflicts,
    consequences,
    expected_payoff,
    experiment,
    layout,
    preference,
)
from research.distinctions import Attempt
from research.inquiry import forecast


class OneMoreTrial(unittest.TestCase):
    def test_budget_and_action_marginal_of_yoked_queries(self):
        shape = (len(CASES), 2)
        score = np.arange(np.prod(shape)).reshape(shape)
        chosen = allocation(score)
        self.assertEqual(chosen.shape, (len(MENUS), 2, 2))
        np.testing.assert_array_equal(chosen[:, 1, 1], 1)
        np.testing.assert_array_equal(allocation(np.zeros(shape)), 0.25)
        yoked = np.repeat(chosen.mean(axis=1, keepdims=True), 2, axis=1)
        np.testing.assert_array_equal(chosen.sum(axis=1), yoked.sum(axis=1))
        np.testing.assert_allclose(yoked.sum(axis=2), 0.5)

    def test_true_gain_uses_both_answers_then_an_independent_decision(self):
        tables, visits = layout(9405)
        self.assertEqual(tuple(tables), WORLDS)
        truth = tables["relation"]
        history = [Attempt(CASES[x], int(a), int(u < truth[x, a]), ()) for x, a, u in visits]
        f = forecast(history, CASES)
        base, gain = consequences(f, truth)
        expected = 0
        for z, (left, right) in enumerate(f.mean):
            if abs(left - right) <= 1e-10:
                expected += sum(truth[z]) / 2
            else:
                expected += truth[z, int(right > left)]
        self.assertAlmostEqual(base, expected / len(CASES))
        for x, a in product((0, 5), (0, 1)):
            samples = []
            for reward in (0, 1):
                g = forecast([*history, Attempt(CASES[x], a, reward, ())], CASES)
                samples.append(expected_payoff(g.mean, truth))
            expected = (1 - truth[x, a]) * samples[0] + truth[x, a] * samples[1]
            self.assertAlmostEqual(gain[x, a] + base, expected)

    def test_no_selector_can_gain_in_a_flat_world(self):
        _, visits = layout(9406)
        row, _, gains, counts = experiment(9406, "flat", np.full((len(CASES), 2), 0.5), visits)
        self.assertEqual(counts.sum(), 16)
        np.testing.assert_allclose(gains, 0)
        self.assertEqual(row.before, 0.5)
        for policy in POLICIES:
            self.assertEqual(getattr(row, policy), 0)

    def test_conflict_filter_uses_only_beliefs_and_all_tied_uncertainty_maxima(self):
        tables, visits = layout(9405)
        _, f, _, _ = experiment(9405, "relation", tables["relation"], visits)
        desired = []
        for menu in MENUS:
            candidates = list(product(menu, (0, 1)))
            entropy_rank = [f.mean[x, a] * (1 - f.mean[x, a]) for x, a in candidates]
            most = [pair for pair, u in zip(candidates, entropy_rank) if max(entropy_rank) - u <= 1e-10]
            irrelevant = all(
                np.array_equal(preference(f.after(x, a, r)), preference(f.mean))
                for x, a in most
                for r in (0, 1)
            )
            desired.append(irrelevant and max(f.gains()[x, a] for x, a in candidates) > 1e-10)
        np.testing.assert_array_equal(conflicts(f), desired)

    def test_copying_a_wire_does_not_add_any_evidence_about_the_paying_cue(self):
        for wiring in ("AB", "BA", "AAB", "ABB"):
            cases, history = alias_case(wiring)
            self.assertEqual(len(history), 32)
            self.assertEqual({e.origin for e in history}, {cases[0], cases[3]})
            self.assertEqual(len(set(cases)), 4)
            for cue in "AB":
                k = wiring.index(cue)
                self.assertTrue(all(e.reward == (e.action == e.origin[k]) for e in history))
                self.assertEqual(cases[1][k], int(cue == "B"))
                self.assertNotEqual(cases[1][k], cases[2][k])

    def test_strict_answers_can_reflect_the_wiring_not_the_history(self):
        for wiring in ("AB", "BA", "AAB", "ABB"):
            cases, history = alias_case(wiring)
            tree, mix, witness, f = alias_readouts(cases, history)
            self.assertEqual(witness, "!!")
            self.assertEqual(tree, "01" if wiring[0] == "A" else "10")
            self.assertEqual(mix, {"AAB": "01", "ABB": "10"}.get(wiring, ".."))
            self.assertGreater(f.gains()[1].max(), f.gains()[0].max())
            for outcome, target in ((1, "01"), (0, "10")):
                new = [*history, Attempt(cases[1], 0, outcome, ())]
                self.assertNotIn(cases[2], [e.origin for e in new])
                tree, mix, witness, updated = alias_readouts(cases, new)
                self.assertEqual(witness, "--")
                self.assertEqual((tree, mix), (target, target))
                np.testing.assert_allclose(f.after(1, 0, outcome), updated.mean)
