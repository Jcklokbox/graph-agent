import unittest
from random import Random

from eval.scripts.effect_dual import SITES, Field, Pairs
from eval.scripts.effect_mixed import live
from eval.scripts.effect_outcomes import PairNext, payoff


class Observed:
    def __init__(self):
        self.feedback = []

    def step(self, x):
        return len(self.feedback) % 2

    def learn(self, y):
        self.feedback.append(y[-1])


class TestDual(unittest.TestCase):
    def test_payoff_gets_previous_local_outcome_not_intervening_one(self):
        world = Field(0, start=3310000, roles=SITES)
        actor = Observed()
        log = []

        def record(k, take, old, won, long):
            log.append((k, take, old, won, long))
            return payoff(k, take, old, won, long)

        live(0, world, "test", actor=actor, site_rate=record)
        expected = []
        prev = {}
        for t, e in enumerate(world.events):
            if e.role not in SITES:
                continue
            if e.role in prev:
                j = prev[e.role]
                expected.append((e.role, t % 2 == e.target, j % 2 == e.target, actor.feedback[j], t - j >= 8))
            prev[e.role] = t
        self.assertEqual(log, expected)

    def test_full_actor_pair_control_matches_the_local_draw(self):
        a, b = Pairs(None), PairNext(7)
        rng = Random(81)
        for t in range(12):
            u, y = rng.randrange(2), rng.randrange(2)
            a.observe(u, y)
            b.observe(u, y)
            copy = Random()
            copy.setstate(b.rng.getstate())
            p = a.plan(copy)
            self.assertEqual(b.choose(t), int(p.rates[1] + p.difference > p.rates[0]))
