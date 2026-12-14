from unittest import TestCase

from journey.linked import LinkedAgent
from occasion.field import Field
from occasion.supported import SupportedAgent, SupportedChoice


class PaidSupport(TestCase):
    def test_no_mark_no_replacement(self):
        old = LinkedAgent(3, 3, 1)
        new = SupportedAgent(3, 3, 1)
        x = (0, 0.5, 0)
        for j in range(160):
            a = new.step(x)
            self.assertEqual(a, old.step(x))
            self.assertEqual(new.last_decision, old.last_decision)
            x = (0, float(a == (j >= 60)), 0)
            old.learn(x)
            new.learn(x)

    def test_both_accounts_keep_only_the_actual_choice(self):
        actor = SupportedAgent(4, 2, 3)
        switched = 0
        x = (0, 0, 0, 0.5)
        for j in range(120):
            mark = (j * 3 + j // 5 + j // 7) % 2
            for k in range(5):
                a = actor.step(x)
                why = actor.last_decision
                self.assertEqual(why.action, a)
                self.assertIn(str(a), why.explain())
                self.assertIsInstance(why.recheck, bool)
                if isinstance(why, SupportedChoice):
                    self.assertGreater(why.remembered.support, 0)
                    self.assertIsNotNone(why.remembered.mark)
                    switched += a != why.regular.action
                if k == 2:
                    command = a
                if k == 0:
                    y = (0, 0, 1, 0.5)
                if k == 1:
                    y = (0, 1, 1, 0.5)
                if k == 2:
                    y = (1, 1, 1, 0.5)
                if k == 3:
                    y = (1, command, 0, 0.5)
                if k == 4:
                    next_mark = ((j + 1) * 3 + (j + 1) // 5 + (j + 1) // 7) % 2
                    y = (0, next_mark, 0, 0.93 if command == mark else 0.09)
                self.assertEqual(actor.pending[:2], (x[:3], a))
                self.assertEqual(actor.motor.pending, (x[:3], a))
                actor.learn(y)
                self.assertEqual(actor.sites[x[:3]].previous, (a, y[-1]))
                self.assertEqual(actor.motor.trail[-1], (x[:3], a, y[-1]))
                x = y
        self.assertGreater(switched, 0)
        self.assertEqual(actor.events, 600)
        self.assertEqual(actor.motor.t, 600)

    def test_relabel_observations(self):
        x = Field("reed", 58, "lure", namespace="supported-test")
        y = Field("reed", 58, "lure", namespace="supported-test")
        y.frames = [(d, 1 - b, a, 1 - c) for a, b, c, d in x.frames]
        y.index = (x.index + 2) % 5
        self.assertEqual(x.pair(build=SupportedAgent), y.pair(build=SupportedAgent))
