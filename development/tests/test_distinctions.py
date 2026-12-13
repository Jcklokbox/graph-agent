"""Arithmetic of evidence, conditional independence and real-feedback boundaries."""

import unittest
from itertools import product
from math import lgamma, log, log2
from random import Random

from research.distinctions import (
    Attempt,
    Distinctions,
    Question,
    Region,
    _lengths,
    _region,
    fit,
    same_partitions,
)


def cost(counts):
    """Independent closed form for coding an ordered symmetric-Dirichlet sequence."""
    k = len(counts)
    nats = lgamma(sum(counts) + k / 2) - lgamma(k / 2)
    return (nats - sum(lgamma(n + 0.5) - lgamma(0.5) for n in counts)) / log(2)


def price(rows, actions, labels, classes):
    counts = [[0] * classes, [0] * classes]
    for i in rows:
        counts[actions[i]][labels[i]] += 1
    return 1 + min(sum(map(cost, counts)), cost(tuple(map(sum, zip(*counts)))))


class Arithmetic(unittest.TestCase):
    def test_prefix_and_date_costs_agree_with_enumeration(self):
        rng = Random(23)
        for k in (2, 3, 5):
            for n in (2, 3, 8, 41):
                actions = [rng.randrange(2) for _ in range(2 * n)]
                labels = [rng.randrange(k) for _ in actions]
                rows = tuple(range(0, 2 * n, 2))
                lengths, estimate = _lengths(rows, actions, labels, k)
                for split in range(n + 1):
                    self.assertAlmostEqual(lengths[split], price(rows[:split], actions, labels, k))
                for a in range(2):
                    self.assertAlmostEqual(sum(estimate.probabilities(a)), 1.0)
                region = _region(rows, actions, labels, k, True)
                alternatives = [
                    2 + log2(n - 1) + lengths[j] + price(rows[j:], actions, labels, k) for j in range(1, n)
                ]
                self.assertAlmostEqual(region.bits, min(2 + lengths[-1], *alternatives))

    def test_question_tree_cost_matches_all_shallow_partitions(self):
        rng = Random(53)
        x = tuple(product((0, 1), repeat=3))
        events = [
            Attempt(bits, a, int(a == (bits[1] if bits[0] else bits[2])), ())
            for _ in range(5)
            for bits in x
            for a in (0, 1)
        ]
        rng.shuffle(events)
        labels = [e.reward for e in events]
        actions = [e.action for e in events]

        def alternatives(rows, tests, remaining):
            # Enumerate prices, with no memoization, structural pruning or time cuts.
            yield 2 + price(rows, actions, labels, 2)
            if not remaining:
                return
            for j in tests:
                rest = tests - {j}
                parts = [[i for i in rows if events[i].origin[j] == b] for b in (0, 1)]
                for left, right in product(*(alternatives(p, rest, remaining - 1) for p in parts)):
                    yield 1 + log2(len(tests)) + left + right

        for depth in (0, 1, 2):
            costs = list(alternatives(range(len(events)), {0, 1, 2}, depth))
            found = fit(events, labels, 2, depth=depth, dated=False)
            self.assertAlmostEqual(found.bits, min(costs))

    def test_a_real_change_can_be_local_in_time_but_no_date_is_given(self):
        actions = [0, 1] * 40
        labels = [int(i >= 40) for i in range(80)]
        region = _region(tuple(range(2, 79, 2)), actions, labels, 2, True)
        self.assertEqual(region.since, 40)
        self.assertEqual(region.earlier.counts, ((19, 0), (0, 0)))
        self.assertEqual(region.current.counts, ((0, 20), (0, 0)))
        self.assertLess(region.bits, region.stationary_bits)
        self.assertIsNone(_region(tuple(range(80)), actions, labels, 2, False).since)

    def test_one_error_does_not_require_a_new_context(self):
        observations = [Attempt((t % 2,), t % 2, int(t != 16), (0,)) for t in range(64)]
        rule = fit(observations, [e.reward for e in observations], 2)
        self.assertIsInstance(rule, Region)
        self.assertIsNone(rule.since)

    def test_no_individual_bit_predicts_the_parity_rule(self):
        observations = [
            Attempt((i, j, noise), a, int(a == (i ^ j)), (0, 0, 0))
            for _ in range(8)
            for i, j, noise, a in product((0, 1), repeat=4)
        ]
        labels = [e.reward for e in observations]
        one = fit(observations, labels, 2, depth=1)
        self.assertIsInstance(one, Region)
        self.assertFalse(one.current.separate)
        for fixed in (True, False):
            both = fit(observations, labels, 2, fixed=fixed)
            self.assertIsInstance(both, Question)
            self.assertLess(both.bits, one.bits)
            for e in observations:
                table = both.locate(e.origin).current
                self.assertEqual(table.probabilities(e.action)[1] > 0.5, bool(e.reward))
                self.assertIs(table, both.locate((*e.origin[:2], 1 - e.origin[2])).current)

    def test_conditional_relevance_can_differ_between_branches(self):
        events = [
            Attempt((g, i, j), a, int(a == (i if g else j)), ())
            for _ in range(8)
            for g, i, j, a in product((0, 1), repeat=4)
        ]
        rule = fit(events, [e.reward for e in events], 2)
        self.assertEqual(rule.sensor, 0)
        self.assertEqual([c.sensor for c in rule.children], [2, 1])

    def test_equally_priced_witness_can_be_local_and_inverted(self):
        # Sensor copy is inverted only when g=0. Globally no pair is redundant.
        history = [
            Attempt((g, x, copy, z), a, int(a == (z if g else x)), ())
            for _ in range(8)
            for g, x, copy, z, a in product((0, 1), repeat=5)
            if g or copy != x
        ]
        labels = [e.reward for e in history]
        fitted = fit(history, labels, 2)
        query = (0, 0, 0, 1)
        options = list(same_partitions(fitted, history, query))
        self.assertEqual(len(options), 2)
        self.assertEqual(options[0], fitted)
        left, right = options
        self.assertEqual(left.bits, right.bits)
        for e in history:
            self.assertIs(left.locate(e.origin), right.locate(e.origin))
        self.assertGreater(left.locate(query).current.probabilities(0)[1], 0.9)
        self.assertLess(right.locate(query).current.probabilities(0)[1], 0.1)
        for x in (history[0].origin, (1, 0, 0, 1)):
            self.assertEqual(list(same_partitions(fitted, history, x)), [fitted])
        with self.assertRaises(ValueError):
            list(same_partitions(fit(history, labels, 2, fixed=True), history, query))


class Feedback(unittest.TestCase):
    def test_record_only_real_chosen_attempts_using_the_origin(self):
        learner = Distinctions(2, 3)
        first = [1, 0, 0.5]
        a = learner.step(first)
        decision = learner.last_decision
        first[0] = 0
        with self.assertRaises(RuntimeError):
            learner.step(first)
        with self.assertRaises(ValueError):
            learner.learn((1, 0, 0.3))
        with self.assertRaises(ValueError):
            learner.learn((1, 0.4, 0))
        learner.learn((0, 1, 1))
        self.assertEqual(learner.history, [Attempt((1, 0), a, 1, (0, 1))])
        with self.assertRaises(RuntimeError):
            learner.learn((0, 1, 1))
        self.assertEqual(decision.scores, (0.5, 0.5))
        self.assertEqual(learner.model().current.counts[a], (0, 1))
        self.assertEqual(learner.model().current.counts[1 - a], (0, 0))
        self.assertIs(learner.last_decision, decision)
        self.assertEqual(decision.model.current.counts[a], (0, 0))

    def test_invalid_training_alphabet_is_not_silently_reinterpreted(self):
        events = [Attempt((0,), 0, 0, (1,))]
        for labels in ([], [-1], [2]):
            with self.assertRaises(ValueError):
                fit(events, labels, 2)
