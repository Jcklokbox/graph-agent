"""Audit one observation per choice and the matched action interventions."""

import unittest
from dataclasses import replace
from itertools import product

import numpy as np
from eval.scripts.budget_probe import BUDGETS, CASES, episode, layout, schedule
from eval.scripts.price_budget import menu_payoff, reprice
from research.distinctions import Attempt
from research.inquiry import forecast


class Budget(unittest.TestCase):
    def test_gain_for_predicting_all_actions_not_just_maximizing(self):
        cases = tuple(product((0, 1), repeat=2))
        tape = [Attempt(cases[i], a, r, ()) for i, a, r in ((0, 0, 1), (2, 1, 1), (2, 1, 0))]
        f = forecast(tape, cases)
        for i, a in product(range(len(cases)), (0, 1)):
            p = f.mean[i, a]
            yes = f.after(i, a, 1) - f.mean
            no = f.after(i, a, 0) - f.mean
            expected = np.mean(p * yes**2 + (1 - p) * no**2)
            self.assertAlmostEqual(expected, f.prediction_gains()[i, a])

    def test_equal_budgets_shared_actions_and_no_credit_for_missing_trials(self):
        i = 9400
        worlds, _ = layout(512 + i)
        tape = schedule(i)
        truth = worlds["selector"]
        rows = episode(i, "selector", "choice", truth, tape)
        yoked = episode(i, "selector", "yoked", truth, tape, rows[-1].actions)
        assigned = episode(i, "selector", "assigned", truth, tape)
        self.assertEqual([r.locations for r in assigned], [r.locations for r in yoked])
        self.assertEqual([r.samples for r in rows], list(BUDGETS))
        for a, b in zip(rows, yoked):
            self.assertEqual(a.actions, b.actions)
            self.assertEqual(b.locations, "".join(map(str, tape.shuffle[: a.samples])))
            for r in (a, b):
                self.assertEqual(len(r.actions), r.samples)
                self.assertEqual(len(r.locations), r.samples)
                visits = [
                    (t, tape.menus[t, int(side)], int(move))
                    for t, (side, move) in enumerate(zip(r.locations, r.actions))
                ]
                earned = sum(tape.draws[t, x, move] < truth[x, move] for t, x, move in visits)
                self.assertEqual(earned, r.earned)

        self.assertTrue(0.2 <= reprice(rows[0]) <= 0.8)
        with self.assertRaises(ValueError):
            reprice(replace(rows[0], earned=rows[0].earned + 1))

    def test_frozen_menu_is_uniform_over_tied_actions_not_locations(self):
        # The first stimulus has two good actions (both pay); the other
        # fifteen each have one good action by prediction, but neither pays.
        predictions = np.zeros((16, 2))
        predictions[:, 0] = 1
        predictions[0, 1] = 1
        truth = np.zeros_like(predictions)
        truth[0] = 1
        self.assertAlmostEqual(menu_payoff(predictions, truth), 15 / 120 * 2 / 3)
        self.assertAlmostEqual(menu_payoff(truth, truth), 15 / 120)

    def test_no_access_to_later_outcomes_or_evaluation_table(self):
        tape = schedule(8721)
        n = BUDGETS[0]
        truth = np.full((len(CASES), 2), 0.6)
        first = episode(0, "flat", "predict", truth, tape)
        other = tape.draws.copy()
        other[n - 1 :] = 1 - other[n - 1 :]
        second = episode(0, "other", "predict", truth, replace(tape, draws=other))
        self.assertEqual(first[0].actions, second[0].actions)
        self.assertEqual(first[0].locations, second[0].locations)
        # Truth can differ while all observed rewards remain exactly the same.
        quiet = replace(tape, draws=np.zeros_like(tape.draws))
        a = episode(0, "flat", "greedy", truth, quiet)
        b = episode(0, "changed", "greedy", truth * 0.1, quiet)
        self.assertEqual(a[-1].actions, b[-1].actions)
        self.assertEqual(a[-1].locations, b[-1].locations)
        self.assertNotEqual(a[-1].prospects, b[-1].prospects)
