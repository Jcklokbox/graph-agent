import unittest
from random import Random

from research.draw_agent import DrawNow, draw_rates
from research.season_agent import SeasonAgent


class SamplingTests(unittest.TestCase):
    def test_exact_immediate_mean_and_one_shared_source(self):
        class NonOrdinary:
            def random(self):
                return 0.999999999

        a = DrawNow(2)
        x, y = (0, 0), (1, 0)
        for t in range(24):
            a._record(x, t % 2, t % 3 == 0, y)
            a._record(y, 1, t % 2, x)
        offer = a.offer(x)
        model = a.places[x].ordinary
        rates, source = draw_rates(model, offer.current, offer.now, NonOrdinary())
        self.assertIn("non-ordinary", source)
        w = offer.current.weights[1]
        for r, p, q in zip(rates, model.view.rates, offer.now):
            self.assertTrue(0 <= r <= 1)
            self.assertAlmostEqual(w * p + (1 - w) * r, q)

    def test_memory_is_unaltered_on_the_same_real_experience(self):
        a, b = DrawNow(2), SeasonAgent(2)
        x, y = (1, 1), (0, 1)
        for t in range(40):
            for m in (a, b):
                m._record(x, t % 2, t % 3 == 0, y)
                m._record(y, t % 3 == 0, t % 2, x)
            self.assertEqual(a.offer(x).current, b.offer(x).current)
            self.assertEqual(a.offer(y).options, b.offer(y).options)
            self.assertEqual(a.offer(x).scores, b.offer(x).base)
        before = a.motion.events
        samples = [a.offer(x, Random(i)) for i in range(48)]
        self.assertTrue(any(d.now != a.offer(x).now for d in samples))
        for d in samples:
            self.assertTrue(all(0 <= p <= 1 for p in d.now))
            self.assertIn(d.source, d.explain(0))
        self.assertEqual(a.motion.events, before)
