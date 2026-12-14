import pickle
import unittest
from itertools import product
from random import Random

from research.revision_agent import RevisionAgent, Starts


class PeriodTests(unittest.TestCase):
    def test_explicit_segmentations_score_only_chosen_actions(self):
        data = [(0, 1), (1, 0), (0, 1), (1, 1), (0, 0), (0, 0)]
        h = 0.125
        m = Starts(h, limit=None)
        for action, won in data:
            m.observe(action, won)
        # Integrate every history of changes between observations, not
        # only the possible last change. Use independent counting code.
        mean = [0.0, 0.0]
        normalizer = 0
        spans = {}
        for cuts in product((False, True), repeat=len(data) - 1):
            mass = h ** sum(cuts) * (1 - h) ** (len(cuts) - sum(cuts))
            for reset, (a, y) in zip((True, *cuts), data):
                if reset:
                    counts = [[0.5, 0.5], [0.5, 0.5]]
                    span = 0
                mass *= counts[a][y] / sum(counts[a])
                counts[a][y] += 1
                span += 1
            normalizer += mass
            spans[span] = spans.get(span, 0) + mass
            for a in range(2):
                mean[a] += mass * (h / 2 + (1 - h) * counts[a][1] / sum(counts[a]))
        for r in m.periods:
            self.assertAlmostEqual(r.mass, spans[sum(r.tries)] / normalizer)
        self.assertEqual(len(m.periods), len(data))
        for p, q in zip(m.view.rates, mean):
            self.assertAlmostEqual(p, q / normalizer)

    def test_old_evidence_can_lose_weight_without_rewarding_an_untried_alternative(self):
        m, static = Starts(), Starts(0)
        for a, y in [(1, 0), (0, 1)] * 40 + [(0, 0)] * 5:
            m.observe(a, y)
            static.observe(a, y)
        self.assertLess(m.view.rates[0], 0.2)
        self.assertGreater(m.view.rates[1], 0.4)
        self.assertLess(m.view.rates[1], 0.5)
        self.assertGreater(static.view.rates[0], 0.8)
        self.assertLess(static.view.rates[1], 0.1)
        self.assertEqual(m.view.span, 5)
        self.assertLessEqual(len(m.periods), 16)
        self.assertAlmostEqual(sum(r.mass for r in m.periods), 1.0)

    def test_a_never_sampled_action_stays_neutral_and_renaming_commutes(self):
        a, b = Starts(), Starts()
        for i in range(70):
            a.observe(0, i % 3 == 2)
            b.observe(1, i % 3 == 2)
            self.assertAlmostEqual(a.view.rates[1], 0.5)
            self.assertEqual(a.view.rates, b.view.rates[::-1])
        fresh = Starts(1)
        fresh.observe(0, 1)
        self.assertEqual(fresh.view.rates, (0.5, 0.5))
        for h, n in [(-0.2, 1), (1.1, 1), (0.5, 0)]:
            with self.assertRaises(ValueError):
                Starts(h, n)


class RevisionTests(unittest.TestCase):
    def test_weight_matches_frozen_predictions_before_one_real_update(self):
        a = RevisionAgent(2, 7)
        rng = Random(23)
        x = (0, 1, 0.5)
        for t in range(90):
            u = a.step(x)
            d = a.last_decision
            report = d.explain()
            f = d.offer.current
            p = f.plain.rates[u]
            q = f.path.mean[2 * x[-1] + u] if t else 0.5
            y = int(u == x[0] ^ rng.randrange(2)) if t < 30 else x[0] ^ u
            plain = f.share * (p if y else 1 - p)
            path = (1 - f.share) * (q if y else 1 - q)
            self.assertAlmostEqual(plain + path, d.offer.now[u] if y else 1 - d.offer.now[u])
            z = (rng.randrange(2), rng.randrange(2), y)
            a.learn(z)
            self.assertAlmostEqual(a.share[x[:2]], 0.995 * plain / (plain + path) + 0.0025)
            self.assertEqual(report, d.explain())
            self.assertEqual(a.ordinary[x[:2]].view.visits, f.plain.visits + 1)
            x = z
        self.assertEqual(sum(m.view.visits for m in a.ordinary.values()), 90)
        self.assertEqual(a.motion.events, 90)

    def test_imagination_and_visits_elsewhere_do_not_age_this_history(self):
        a = RevisionAgent(2, 14)
        x, y = (0, 1), (1, 1)
        for i in range(24):
            a._record(x, i % 2, i % 2, y)
        old = pickle.dumps((a.ordinary, a.share, a.laws))
        for i in range(10):
            a.offer(x, Random(i))
            a.offer(y, Random(i))
        self.assertEqual(old, pickle.dumps((a.ordinary, a.share, a.laws)))
        before = a.ordinary[x].view, a.share[x]
        for i in range(30):
            a._record(y, 0, i % 3 == 0, y)
        self.assertEqual(before, (a.ordinary[x].view, a.share[x]))
        self.assertFalse(any(o.forecast.plain.visits == 0 for o in a.offer(x).options[0].replies))

    def test_a_real_clue_can_beat_the_shared_rates(self):
        a = RevisionAgent(2)
        x, y = (0, 0), (1, 1)
        # Keep the actual outcomes balanced by action but predictable
        # from the preceding reward at y. No task labels reach the actor.
        for s, u in list(product(range(2), repeat=2)) * 22:
            a._record(x, 0, s, y)
            a._record(y, u, int(s == u), x)
        self.assertLess(a.share[y], 0.02)
        f = a._forecast(y, 0, source=x)
        self.assertGreater(min(f.mean[0], f.mean[3]), 0.9)
        self.assertLess(max(f.mean[1], f.mean[2]), 0.1)
