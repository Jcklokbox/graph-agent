import pickle
import unittest
from itertools import product
from random import Random

from research.response_agent import MAPS, SharedResponseAgent, anchor_response
from research.signal_agent import values


class ContrastTests(unittest.TestCase):
    def test_anchoring_all_draws_preserves_each_fixed_response_even_near_a_boundary(self):
        for p, mean, draw in product((0, 1e-12, 0.25, 0.5, 0.99, 1), MAPS, MAPS):
            loss, win = anchor_response(p, mean, draw)
            self.assertTrue(all(0 <= v <= 1 for v in loss + win))
            for b in range(2):
                wanted = (1 - p) * mean[b] + p * mean[b + 2]
                self.assertAlmostEqual((1 - p) * loss[b] + p * win[b], wanted)
            if mean == draw:
                self.assertAlmostEqual(values(p, loss, win)[1], values(p, mean[:2], mean[2:])[1])

    def test_a_big_imaginary_payoff_alone_cannot_finance_a_check(self):
        mean = (0.25, 0.50, 0.25, 0.50)
        always = anchor_response(0.50, mean, (1, 1, 1, 1))
        self.assertEqual(values(0.5, *always), (0.5, 0.5))
        informative = anchor_response(0.5, mean, (0, 1, 1, 0))
        self.assertEqual(values(0.5, *informative), (0.5, 0.75))

    def test_sharing_does_not_create_visits_on_the_unseen_path(self):
        actor = SharedResponseAgent(1, seed=7)
        x, y = (0,), (1,)
        for t in range(48):
            actor._record(x, 0, t % 2, y)
            actor._record(y, 1, 1, x)
        before = pickle.dumps(actor)
        unseen = actor._forecast(y, 1)
        self.assertEqual(unseen.visits, 0)
        self.assertEqual(unseen.renewal, 0)
        self.assertGreater(unseen.mean[1], 0.6)
        self.assertEqual(before, pickle.dumps(actor))
        for t in range(48):
            actor._record(x, 1, t % 2, y)
            actor._record(y, 1, 0, x)
        self.assertGreater(actor.rates[y][1].split, 0.999)
        self.assertEqual(actor.rates[y][1].shared.wins, 48)
        self.assertEqual(actor.rates[y][1].shared.losses, 48)
        self.assertGreater(actor._forecast(y, 0).mean[1], 0.8)
        self.assertLess(actor._forecast(y, 1).mean[1], 0.1)

    def test_decision_reconstructs_before_the_outcome(self):
        actor = SharedResponseAgent(2, 7, anchor=True)
        rng = Random(6521)
        x = (1, 0, 0.5)
        for t in range(70):
            mean = actor.offer(x[:-1])
            actor.step(x)
            offer = actor.last_decision.offer
            self.assertTrue(offer.anchored)
            self.assertEqual(offer.mean_scores, mean.scores)
            for a, o in enumerate(offer.options):
                self.assertAlmostEqual(o.committed, mean.options[a].committed)
            x = tuple(rng.randrange(2) for _ in range(3))
            actor.learn(x)
