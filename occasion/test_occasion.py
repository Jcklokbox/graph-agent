from copy import deepcopy
from unittest import TestCase

from occasion.agent import OccasionAgent
from occasion.field import Field
from occasion.notebook import Prefix


class Contract(TestCase):
    def test_one_command(self):
        actor = OccasionAgent(3, 2, 1)
        x = [0, 0.5, 1]
        with self.assertRaises(RuntimeError):
            actor.learn(x)
        a = actor.step(x)
        decision = actor.last_decision
        self.assertEqual(a, decision.action)
        self.assertEqual(decision.scores[a], max(decision.scores))
        with self.assertRaises(RuntimeError):
            actor.step(x)
        with self.assertRaises(ValueError):
            actor.learn((1, 2.0, 1))
        y = [1, 0.3, 0]
        actor.learn(y)
        with self.assertRaises(ValueError):
            actor.step(x)
        self.assertLess(actor.step(y), 2)
        self.assertIn("unseen", decision.explain())

    def test_binary_contract_and_opaque_words(self):
        a, b = OccasionAgent(4, 3, 2, 11), OccasionAgent(4, 3, 0, 11)
        with self.assertRaises(ValueError):
            a.step((1, 0.7, 0.2, 1))

        def opaque(x):
            return x[2], x[3], 1 - x[1], x[0]

        xs = [(i % 2, int(i % 3 == 1), 0.5 if i % 2 else 0.1, int(i % 4 < 2)) for i in range(201)]
        for x, y in zip(xs, xs[1:]):
            self.assertEqual(a.step(x), b.step(opaque(x)))
            a.learn(y)
            b.learn(opaque(y))
        self.assertEqual(len(a.past), 32)

    def test_replay_invalid_receipts(self):
        world = Field("reed", 81, "lure", namespace="development-test")
        track, summary = world.pair(build=OccasionAgent)
        self.assertEqual(world.pair(saved=track)[1], summary)
        for j in (0, 1):
            altered = deepcopy(track)
            if j:
                altered[1][1][-1] = -0.3
            else:
                altered[1][0] = str(1 - int(altered[1][0][0])) + altered[1][0][1:]
            with self.assertRaises(ValueError):
                world.pair(saved=altered)
        self.assertEqual(summary["turns"], 2 * world.total)
        self.assertGreaterEqual(summary["ceiling"], summary["expected"])

    def test_unaffected_control(self):
        world = Field("clay", 90, "weather", namespace="development-test")
        tape, summary = world.pair(build=Prefix)
        self.assertEqual(len(tape), 1)
        self.assertEqual(world.pair(saved=tape)[1], summary)
        self.assertEqual(world.best[0], world.best[1])
        self.assertNotEqual(world.rates[0], world.rates[1])
