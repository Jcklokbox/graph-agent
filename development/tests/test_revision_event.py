import pickle
import unittest
from itertools import pairwise
from random import Random

from research.event_agent import EventAgent, Registers


class EventTests(unittest.TestCase):
    def test_persistent_last_event_is_not_a_last_step_or_privileged_delay(self):
        r = Registers(3)
        self.assertEqual(len(r.questions), 12)
        i = r.questions.index((0, 1, 2))
        self.assertIsNone(r.read()[i])
        r.observe((1, 1, 0))
        for t in range(80):
            r.observe((0, t % 2, 1))
        self.assertEqual(r.read()[i], 0)
        self.assertEqual(r.read((1, 0, 1))[i], 1)
        self.assertEqual(r.read()[i], 0)
        self.assertLessEqual(len(r.frames), 6)

    def test_actual_arrival_reuses_the_hypothetical_register_read_not_the_next_reward(self):
        a = EventAgent(3, seed=2)
        x, y = (1, 0, 1), (1, 1, 0)
        for t in range(4):
            a._record(x, t % 2, 1, y)
            a._record(y, 0, 1, x)
        before = pickle.dumps(a)
        o = a.offer(x, Random(9))
        self.assertEqual(before, pickle.dumps(a))
        expected = o.options[1].replies[0].forecast.readings
        self.assertNotEqual(o.current.readings, expected)
        a._record(x, 1, 0, y)
        self.assertEqual(a.offer(y).current.readings, expected)
        self.assertEqual(a.motion.events, 9)

    def test_only_future_observations_can_reweight_a_frozen_explanation(self):
        a = EventAgent(3, seed=82)
        rng = Random(102)
        x = (1, 0, 1, 0.5)
        for t in range(70):
            u = a.step(x)
            d = a.last_decision
            report = d.explain()
            f = d.offer.current
            p = f.mean[2 * x[-1] + u] if t else 0.5
            y = rng.randrange(2)
            cells = [f.path.mean[2 * x[-1] + u] if t else 0.5, f.plain.rates[u]] + [
                f.pair(i)[u] for i in range(len(f.questions))
            ]
            before = [w * (q if y else 1 - q) for w, q in zip(f.weights, cells)]
            self.assertAlmostEqual(sum(before), p if y else 1 - p)
            z = (*(rng.randrange(2) for _ in range(3)), y)
            a.learn(z)
            place = a.places[x[:3]]
            self.assertAlmostEqual(sum(place.weights), 1.0)
            for w, b, v in zip(place.weights, place.prior, before):
                self.assertAlmostEqual(w, 0.995 * v / sum(before) + 0.005 * b)
            self.assertEqual(d.explain(), report)
            x = z
        self.assertEqual(sum(m.ordinary.view.visits for m in a.places.values()), 70)

    def test_the_actor_can_use_a_nonadjacent_event_despite_a_conflicting_last_bit(self):
        a = EventAgent(3)
        rng = Random(81)
        query = (0, 1, 0)
        sequence = [rng.randrange(2) for _ in range(160)] + [0]
        for v, next_v in pairwise(sequence):
            a._record((1, 0, v), 0, 0, (0, 0, 0))
            a._record((0, 0, 0), 0, 0, query)
            u = rng.randrange(2)
            a._record(query, u, int(u == v), (1, 0, next_v))
        for v in range(2):
            a._record((1, 0, v), 0, 0, (0, 0, 0))
            a._record((0, 0, 0), 0, 0, query)
            f = a.offer(query).current
            self.assertGreater(f.weights[2 + f.questions.index((0, 1, 2))], 0.8)
            self.assertGreater(f.mean[v], f.mean[1 - v])
            a._record(query, v, 1, (1, 0, 1))
