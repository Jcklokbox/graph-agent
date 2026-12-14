import pickle
import unittest
from itertools import product
from math import prod
from random import Random

from eval.scripts.quiet_transfer import TRAIN, N, Tape
from research.origin_agent import OriginAgent, Origins
from research.response_agent import Responses


class OriginTests(unittest.TestCase):
    def test_posterior_uses_pre_outcome_predictions_on_the_same_events(self):
        observations = [((0, 1), 1, 0, 1), ((0, 0), 1, 0, 0), ((1, 1), 0, 1, 1), ((1, 0), 1, 1, 0)] * 4
        learner = Origins(2)
        reference = {}
        likelihoods = [[0.50], [0.25], [0.25]]
        for visit, (x, s, a, y) in enumerate(observations, 1):
            for i, feature in enumerate((None, *x)):
                law = reference.setdefault((i, feature), Responses())
                p = law.forecast(visit, 0.005, True).mean[2 * s + a]
                likelihoods[i].append(p if y else 1 - p)
                law.observe(visit, 0.005, True, s, a, y)
            learner.observe(x, visit, 0.005, True, s, a, y)
            normalizer = sum(map(prod, likelihoods))
            for actual, history in zip(learner.weights, likelihoods):
                self.assertAlmostEqual(actual, prod(history) / normalizer)

    def test_a_bit_can_transfer_even_when_the_full_departure_is_new(self):
        flexible, exact = Origins(3), Origins(3, exact=True)
        stream = [
            (x, s, a)
            for x in product((0, 1), repeat=3)
            if x[1:] != (1, 1)
            for s, a in product((0, 1), repeat=2)
        ] * 5
        Random(98).shuffle(stream)
        for t, (x, s, a) in enumerate(stream, 1):
            for memory in (flexible, exact):
                memory.observe(x, t, 0.005, True, s, a, int(a == x[0] ^ s))
        self.assertGreater(flexible.weights[1], 0.99)
        before = pickle.dumps((flexible, exact))
        for bit in (0, 1):
            x = (bit, 1, 1)
            q = flexible.forecast(x, t + 1, 0.005, True)
            self.assertEqual(exact.forecast(x, t + 1, 0.005, True).mean, (0.5,) * 4)
            for s in (0, 1):
                self.assertGreater(q.mean[2 * s + (s ^ bit)], 0.9)
                self.assertLess(q.mean[2 * s + (1 - s ^ bit)], 0.1)
        self.assertEqual(before, pickle.dumps((flexible, exact)))

    def test_the_current_decision_gets_the_real_source_and_the_future_gets_the_proposed_one(self):
        actor = OriginAgent(2, 7)
        x = (0, 0, 0.5)
        for t in range(12):
            old = actor.source
            actor.step(x)
            d = actor.last_decision
            self.assertEqual(d.offer.current.source, old)
            for option in d.offer.options:
                for reply in option.replies:
                    self.assertEqual(reply.forecast.source, x[:-1])
            explanation = d.explain()
            y = (t % 2, (t // 2) % 2, (t // 3) % 2)
            actor.learn(y)
            self.assertEqual(actor.source, x[:-1])
            self.assertEqual(explanation, d.explain())
            x = y
        self.assertEqual(actor.motion.events, 12)
        self.assertEqual(actor.visits.total(), 12)

    def test_partition_has_no_overlap_and_only_new_combinations_not_new_values(self):
        for i in range(N):
            s = Tape(i)
            train = {t.source for t in s.trials[:TRAIN]}
            test = {t.source for t in s.trials[TRAIN:]}
            self.assertFalse(train & test)
            self.assertEqual((len(train), len(test)), (6, 2))
            self.assertNotIn(s.junction, train | test)
            for j in range(4):
                self.assertLessEqual({x[j] for x in test}, {x[j] for x in train})
            self.assertEqual({s.polarity("cue", x) for x in test}, {0, 1})
