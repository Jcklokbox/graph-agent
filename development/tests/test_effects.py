import pickle
import unittest
from copy import deepcopy
from dataclasses import replace
from itertools import product
from random import Random
from types import SimpleNamespace

from research.effect_agent import EffectAgent
from research.effects import Effects, Return, advantage, bucket


def exhaustive(rows):
    # Directly enumerate stationary deterministic policies and the
    # invariant distribution of their resulting two-state chain.
    total = sum(r.count for r in rows)
    best = 0.0
    for policy in product((0, 1), repeat=2 * len(rows)):
        to_one, pay = [0.0, 0.0], [0.0, 0.0]
        for j, r in enumerate(rows):
            for s, rates in enumerate((r.after_zero, r.after_one)):
                a = policy[2 * j + s]
                to_one[s] += r.count * a / total
                pay[s] += r.count * rates[a] / total
        a, b = to_one[0], 1 - to_one[1]
        score = (a * pay[1] + b * pay[0]) / (a + b) if a + b else max(pay)
        best = max(best, score)
    return best


class TestReturns(unittest.TestCase):
    def test_return_offset_matches_enumerating_closed_loop_policies(self):
        rng = Random(23)
        for _ in range(60):

            def rates():
                return (rng.randrange(10) / 10, rng.randrange(10) / 10)

            rows = [Return(0, 1, rates(), rates()), Return(2, 3, rates(), rates())]
            d = advantage(rows)
            average = sum(r.count * max(r.after_zero[0], r.after_zero[1] + d) / 4 for r in rows)
            self.assertAlmostEqual(average, exhaustive(rows))
            flipped = [Return(r.absence, r.count, r.after_one[::-1], r.after_zero[::-1]) for r in rows]
            self.assertAlmostEqual(advantage(flipped), -d)

    def test_costly_choice_can_be_worth_making(self):
        # 0 pays more in either state but exhausts the next opportunity.
        # Always 0 yields .45, alternating yields .60 per encounter.
        d = advantage([Return(1, 1, (0.45, 0.25), (0.95, 0.25))])
        self.assertAlmostEqual(d, 0.35)
        self.assertGreater(0.25 + d, 0.45)
        self.assertLess(0.25 + d, 0.95)
        self.assertEqual(advantage([]), 0)
        self.assertEqual(advantage([Return(0, 3, (0.3, 0.7), (0.3, 0.7))]), 0)
        self.assertEqual(advantage([Return(0, 3, (0.9, 0.2), (0.1, 0.9))]), 0)

    def test_prior_is_symmetric_and_shared_draws_stay_shared(self):
        t = SimpleNamespace(events=0)
        m = Effects(t)
        m.observe(0, 1)
        with self.assertRaises(ValueError):
            m.observe(0, 0)
        t.events += 2
        m.observe(1, 0)
        t.events += 4
        m.observe(0, 1)
        t.events += 2
        self.assertEqual(m.view.uses, (0.5, 0.5))
        self.assertEqual(m.view.pauses, (0.5, 0.5))
        rng = Random(17)
        found = set()
        for _ in range(30):
            plan = m.plan(rng)
            for a, form in enumerate(plan.forms):
                found.add(form)
                if form in ("neither", "gap"):
                    for r in plan.rows:
                        self.assertEqual(r.after_zero[a], r.after_one[a])
                if form in ("neither", "choice"):
                    self.assertEqual(plan.rows[0].after_zero[a], plan.rows[1].after_zero[a])
        self.assertEqual(len(found), 4)
        self.assertEqual(bucket(50000), 7)

    def test_score_uses_only_old_outcomes_and_updates_only_chosen_law(self):
        t = SimpleNamespace(events=0)
        m = Effects(t)
        # Three arrivals with no prior local visit, then after 0, after 1.
        for u, y in [(0, 1), (1, 1), (1, 0)]:
            m.observe(u, y)
            t.events += 3
        self.assertEqual(m.actions[0].weights, (0.25,) * 4)
        # Opposite outcomes in two different contexts: likelihood .25
        # under the split and .125 under pooling, hence 2:1 posterior.
        self.assertAlmostEqual(m.view.uses[1], 2 / 3)
        self.assertAlmostEqual(m.view.pauses[1], 0.5)
        self.assertEqual(m.previous, 1)
        self.assertEqual(m.visits, 3)
        self.assertEqual(sum(m.gaps.values()), 2)


class TestActing(unittest.TestCase):
    def test_only_the_local_carry_changes_not_the_draws_or_experience(self):
        a = EffectAgent(2, seed=5)
        x, y = (0, 0), (1, 1)
        rng = Random(37)
        last = 0
        for t in range(80):
            u = rng.randrange(2)
            a._record(x, u, int(u == 0 and last == 1), y)
            a._record(y, 1 - u, rng.randrange(2), x)
            last = u
        b = deepcopy(a)
        b.anticipate_return = False
        state = pickle.dumps(a)
        d = a.offer(x)
        self.assertGreater(d.difference, 0)
        self.assertEqual(replace(d, difference=0.0), b.offer(x))
        self.assertAlmostEqual(d.scores[1] - d.scores[0], d.base[1] - d.base[0] + d.difference)
        self.assertIn("Returning after 1 vs 0", d.explain(1))
        for seed in range(10):
            p = a.offer(x, Random(seed))
            self.assertEqual(replace(p, difference=0.0), b.offer(x, Random(seed)))
        self.assertEqual(pickle.dumps(a), state)
        self.assertEqual(a.motion.events, 160)
        self.assertEqual(a.places[x].ordinary.visits, 80)
        self.assertIs(b.places[x].ordinary.motion, b.motion)
