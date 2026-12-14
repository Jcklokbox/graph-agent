import unittest
from copy import copy
from dataclasses import replace
from itertools import pairwise
from random import Random

from eval.scripts.effect_local import one_return
from eval.scripts.effect_mixed import ROLES, SITES, Choice, Field, Myopic, Next, live
from research.effect_agent import EffectAgent


class Fixed:
    def __init__(self):
        self.events = []

    def step(self, x):
        self.events.append(x)
        return 0

    def learn(self, y):
        self.events.append(y)


class TestLife(unittest.TestCase):
    def test_replay_and_other_outside_events_do_not_change_with_choices(self):
        field = Field(0, start=2910000)
        changed = copy(field)
        changed.events = [replace(e, target=1 - e.target) if e.role == "use" else e for e in field.events]
        a, b = Fixed(), Fixed()
        left, right = (live(0, f, "fixed", actor=agent) for f, agent in ((field, a), (changed, b)))
        self.assertEqual(len(a.events), 2 * len(field.events))
        self.assertEqual(len(b.events), len(a.events))
        for x, y in zip(left, right):
            if x.role == "use":
                self.assertNotEqual(x.expected, y.expected)
            else:
                self.assertEqual(x, y)
        for j, e in enumerate(field.events):
            self.assertEqual(e.role == "yoked", j in field.replay)

    def test_no_site_labels_or_skipped_work(self):
        field = Field(0, start=2910000)
        seen = {}
        for e in field.events:
            seen.setdefault(e.frame, e.role)
            self.assertEqual(seen[e.frame], e.role)
        self.assertEqual(set(seen.values()), set(ROLES))
        self.assertEqual(len(seen), 8)
        self.assertEqual(sum(e.early for e in field.events), 48)
        for k in SITES:
            times = [j for j, e in enumerate(field.events) if e.role == k]
            self.assertTrue(all(b - a >= 3 for a, b in pairwise(times)))

    def test_paired_continuation_does_not_change_frozen_predictions(self):
        a, b, c = (cls(2) for cls in (EffectAgent, Myopic, Next))
        x, y = (0, 0), (1, 1)
        for j in range(10):
            for m in (a, b, c):
                m._record(x, j % 2, int(j % 3 == 0), y)
                m._record(y, j % 2, int(j % 3 == 1), x)
        for rng in (None, 1, 3, 7):
            p, q, r = (m.offer(x, None if rng is None else Random(rng)) for m in (a, b, c))
            self.assertEqual(q, replace(p, difference=0.0))
            self.assertEqual(r, replace(p, difference=p.weight * one_return(p.plan) if p.plan else 0))
        m = Choice(2).empty.ordinary
        self.assertEqual(m.actions[0].weights, (0, 1, 0, 0))
