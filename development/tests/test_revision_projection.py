import pickle
import unittest
from random import Random

from research.event_agent import EventAgent


class ProjectionTests(unittest.TestCase):
    def test_shared_rate_has_a_real_source_and_a_preview_is_not_a_visit(self):
        a = EventAgent(3, share=True)
        x, y, z = (1, 0, 1), (1, 0, 0), (0, 1, 1)
        for t in range(8):
            a._record(x, 0, 1, x)
        before = pickle.dumps(a)
        key = a.book.questions.index((0, 1, 1))
        borrowed = a._forecast(y, 0, source=x)
        unrelated = a._forecast(z, 0, source=x)
        self.assertEqual(pickle.dumps(a), before)
        self.assertEqual(borrowed.plain.visits, 0)
        self.assertGreater(borrowed.pair(key)[0], 0.5)
        self.assertAlmostEqual(unrelated.pair(key)[0], 0.5)
        self.assertNotIn(y, a.places)
        self.assertEqual(len(a.pools), 3)

    def test_omissions_are_scored_before_outcome_and_projections_do_not_multiply_visits(self):
        a = EventAgent(3, seed=12, share=True)
        rng = Random(43)
        x = (1, 0, 1, 0.5)
        for t in range(70):
            u = a.step(x)
            d = a.last_decision
            report = d.explain()
            f = d.offer.current
            models = a._questions(x[:-1])
            y = rng.randrange(2)
            v = f.readings[0]
            if v is not None:
                rates = [store.tables[0][2 * v + u] for store in models.stores]
                masses = [w * (p if y else 1 - p) for p, w in zip(rates, f.context[0])]
                self.assertAlmostEqual(sum(masses), f.pair(0)[u] if y else 1 - f.pair(0)[u])
            z = (*(rng.randrange(2) for _ in range(3)), y)
            a.learn(z)
            updated = a.places[x[:3]]
            if v is not None:
                for w, b, m in zip(updated.context[0], updated.base, masses):
                    self.assertAlmostEqual(w, 0.995 * m / sum(masses) + 0.005 * b)
            self.assertEqual(d.explain(), report)
            self.assertEqual(sum(m.ordinary.view.visits for m in a.places.values()), t + 1)
            for place, memory in a.places.items():
                self.assertEqual(memory.ordinary.view.visits, a.visits[place])
                # The cached mixture must include new observations in its neighbors.
                previous = memory.tables
                memory.refresh()
                self.assertEqual(previous, memory.tables)
            x = z
        self.assertLessEqual(len(a.pools), 3 * 4)
