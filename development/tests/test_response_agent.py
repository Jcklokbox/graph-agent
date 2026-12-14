"""An unobserved possibility may be priced; it must never be learned as fact."""

import pickle
import unittest
from dataclasses import FrozenInstanceError
from itertools import product
from math import isfinite
from random import Random

from research.response_agent import MAPS, PRIOR, ResponseAgent, Responses


class ResponseLawTests(unittest.TestCase):
    def test_equal_prior_on_all_boolean_functions_not_just_complementary_ones(self):
        for level in (0, 0.25):
            for row in product((level, 1 - level), repeat=4):
                self.assertEqual(MAPS.count(row), 1)
                self.assertEqual(PRIOR[1 + MAPS.index(row)], 1 / 64)

    def test_forward_filter_matches_explicit_hidden_paths_including_an_unseen_gap(self):
        # Three real rewards at local visits 1, 4 and 5. Integrate every
        # possible choice of expert, not a reconstruction from fitted means.
        h = 0.125
        data = [(1, 0, 1, 1), (4, 1, 1, 0), (5, 0, 0, 1)]
        law = Responses()
        for visit, signal, action, won in data:
            law.observe(visit, h, True, signal, action, won)

        def emission(state, step):
            if not state:
                return (0.5, 0.25, 0.5)[step]  # 0.75 chance of a win on action 1 at visit 4
            _, signal, action, won = data[step]
            p = MAPS[state - 1][2 * signal + action]
            return p if won else 1 - p

        def transition(a, b, distance):
            retained = (1 - h) ** distance
            return retained * int(a == b) + (1 - retained) * PRIOR[b]

        last = [0.0] * len(PRIOR)
        for i, j, k in product(range(len(PRIOR)), repeat=3):
            mass = PRIOR[i] * emission(i, 0)
            mass *= transition(i, j, 3) * emission(j, 1)
            last[k] += mass * transition(j, k, 1) * emission(k, 2)
        for actual, expected in zip(law.weights, last):
            self.assertAlmostEqual(actual, expected / sum(last))
        f = law.forecast(7, h, True)
        models = ((0.75, 0.5, 0.75, 0.5), *MAPS)
        for cell, p in enumerate(f.mean):
            mean = sum(
                last[i] / sum(last) * transition(i, j, 2) * models[j][cell]
                for i, j in product(range(len(PRIOR)), repeat=2)
            )
            self.assertAlmostEqual(mean, p)

    def test_a_reliable_pattern_can_emerge_from_previous_noise(self):
        law = Responses()
        for event in range(128):
            s, action, won = (event >> 1) % 2, event % 2, (event >> 2) % 2
            law.observe(event + 1, 0.005, True, s, action, won)
        before = law.forecast(129, 0.005, True)
        self.assertTrue(all(abs(p - 0.5) < 0.1 for p in before.mean))
        for t in range(128, 160):
            s, action = (t >> 1) % 2, t % 2
            law.observe(t + 1, 0.005, True, s, action, int(s == action))
        after = law.forecast(161, 0.005, True)
        self.assertGreater(min(after.mean[0], after.mean[3]), 0.95)
        self.assertLess(max(after.mean[1], after.mean[2]), 0.05)
        self.assertEqual(law.count, 160)
        self.assertEqual([a.wins + a.losses for a in law.actions], [80, 80])

    def test_gap_is_uncertainty_not_an_extra_training_example(self):
        law = Responses()
        law.observe(1, 0.1, True, 0, 0, 1)
        old = pickle.dumps(law)
        forecast = law.forecast(10, 0.1, True)
        self.assertAlmostEqual(forecast.renewal, 1 - 0.9**9)
        self.assertAlmostEqual(law.forecast(10, 0.1, False).renewal, 0.1)
        self.assertEqual(law.forecast(10, 0, True).renewal, 0.0)
        self.assertEqual(forecast.visits, 1)
        self.assertEqual(old, pickle.dumps(law))

    def test_after_a_long_deterministic_history_one_conflict_stays_finite(self):
        law = Responses()
        for i in range(3000):
            law.observe(i + 1, 0, True, i % 2, 0, i % 2)
        law.observe(3001, 0, True, 0, 0, 1)
        self.assertAlmostEqual(sum(law.weights), 1)
        self.assertTrue(all(isfinite(p) and 0 <= p <= 1 for p in law.forecast(3002, 0, True).mean))


class ActingTests(unittest.TestCase):
    def test_a_sample_can_change_the_decision_but_not_its_evidence(self):
        a = ResponseAgent(1, seed=7)
        x, y = (0,), (1,)
        # First use both paths. The destination's rewards
        # on both paths are balanced across signal and response.
        tape = list(product((0, 1), range(10), (0, 1), (0, 1))) * 3
        Random(23).shuffle(tape)
        for action, coin, reply, outcome in tape:
            a._record(x, action, int(coin < (5 if action else 7)), y)
            a._record(y, reply, outcome, x)
        recent = list(product(range(10), (0, 1), (0, 1))) * 10
        Random(29).shuffle(recent)
        for coin, reply, outcome in recent:
            a._record(x, 0, int(coin < 7), y)
            a._record(y, reply, outcome, x)
        before = pickle.dumps(a)
        self.assertEqual(a.offer(x).ties, (0,))
        law = a.laws[y, 1]
        q = a._forecast(y, 1).renewal
        weights = [(1 - q) * p + q * r for p, r in zip(law.weights, PRIOR)]
        index = 1 + MAPS.index((1, 0, 0, 1))
        choose_map = sum(weights[:index]) + weights[index] / 2

        class TwoDraws:
            def __init__(self, second):
                self.draws = iter((0.0, second))

            def random(self):
                return next(self.draws)

        self.assertEqual(a.offer(x, TwoDraws(0.0)).ties, (0,))
        hypothetical = a.offer(x, TwoDraws(choose_map))
        self.assertEqual(hypothetical.ties, (1,))
        self.assertGreater(hypothetical.mean_scores[0], hypothetical.mean_scores[1])
        self.assertEqual(hypothetical.options[1].replies[0].forecast.selected, index)
        self.assertEqual(before, pickle.dumps(a))

    def test_one_outcome_per_step_and_an_immutable_prior_explanation(self):
        a = ResponseAgent(1, seed=4)
        with self.assertRaises(RuntimeError):
            a.learn((0, 1))
        x = (0, 0.5)
        for _ in range(5):
            n = a.step(x)
            with self.assertRaises(RuntimeError):
                a.step(x)
            with self.assertRaises(ValueError):
                a.learn((0, 0.4))
            decision = a.last_decision
            report = decision.explain()
            with self.assertRaises(FrozenInstanceError):
                decision.offer.current.visits = 0
            x = (1 - x[0], n)
            a.learn(x)
            self.assertEqual(report, decision.explain())
        self.assertEqual(a.motion.events, 5)
        self.assertEqual(sum(m.count for m in a.laws.values()), 5)
        self.assertEqual(a.visits.total(), 5)
        self.assertEqual(a.laws[(0,), None].weights, PRIOR)

    def test_unrelated_steps_do_not_age_a_response(self):
        a = ResponseAgent(2, 4)
        x, y = (0, 0), (0, 1)
        a._record(x, 0, 0, y)
        a._record(y, 1, 0, x)
        before = a._forecast(y, 0)
        for i in range(100):
            a._record(x, i % 2, 1, x)
        self.assertEqual(a._forecast(y, 0), before)

    def test_invalid_prior_is_rejected(self):
        for value in (float("nan"), -0.01, 1.01):
            with self.assertRaises(ValueError):
                ResponseAgent(2, hazard=value)
