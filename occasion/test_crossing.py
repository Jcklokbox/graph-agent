"""Check the stream actually used to pay both sensory and excursion memories."""

from unittest import TestCase

from graph_agent.revisit import RevisitAgent

from occasion.crossing import CrossingAgent
from occasion.field import Field


class Combined(TestCase):
    def test_no_evidence_no_override(self):
        direct = RevisitAgent(2, 3, 0)
        trial = CrossingAgent(2, 3, 0)
        x = (0.5, 1)
        for t in range(112):
            a = trial.step(x)
            self.assertEqual(a, direct.step(x))
            self.assertEqual(trial.last_decision.role, "ordinary")
            x = (float(a == int(t > 43)), 1)
            direct.learn(x)
            trial.learn(x)

    def test_real_payments(self):
        agent = CrossingAgent(4, 2, 3)
        with self.assertRaises(RuntimeError):
            agent.learn((0, 0, 0, 0.5))
        x = (0, 0, 0, 0.5)
        roles = set()
        changed = False
        for j in range(100):
            path = [x[:3], (0, 0, 1), None, x[:3]]
            for step in range(3):
                a = agent.step(x)
                with self.assertRaises(RuntimeError):
                    agent.step(x)
                with self.assertRaises(ValueError):
                    agent.learn((0, 0, 1, -1))
                self.assertEqual(agent.pending[:2], (x[:3], a))
                why = agent.last_decision
                self.assertIn(str(a), why.explain())
                self.assertIsInstance(why.recheck, bool)
                self.assertEqual(why.action, a)
                self.assertAlmostEqual(max(why.scores), why.scores[a])
                roles.add(why.role)
                changed |= why.ordinary.action != a
                if step == 0:
                    sent = a
                    path[2] = (1, a, 0)
                reward = 0.5 if step < 2 else 0.63 if not sent else 0.16 if j < 45 else 0.93
                y = (*path[step + 1], reward)
                agent.learn(y)
                self.assertEqual(agent.trail[-1], (x[:3], a, reward))
                self.assertEqual(agent.sites[x[:3]].previous, (a, reward))
                self.assertIsNone(agent.pending)
                x = y
        self.assertTrue(changed)
        self.assertIn("excursion", roles)
        self.assertEqual(agent.events, 300)
        self.assertEqual(len(agent.trail), 32)
        with self.assertRaises(ValueError):
            agent.step((1, 1, 1, 0.5))

    def test_paid_arrival(self):
        actor = CrossingAgent(2, 2, 1, 9)
        x = (0, 0.5)
        roles = set()
        for _ in range(256):
            a = actor.step(x)
            roles.add(actor.last_decision.role)
            y = (a, 0.75 if a else 0.2)
            actor.learn(y)
            x = y
        self.assertIn("arrival", roles)

    def test_encoding(self):
        x = Field("reed", 91, "lure", namespace="unscored")
        y = Field("reed", 91, "lure", namespace="unscored")
        y.frames = [(c, 1 - a, d, 1 - b) for a, b, c, d in x.frames]
        y.index = (x.index + 1) % 5
        self.assertEqual(x.pair(build=CrossingAgent), y.pair(build=CrossingAgent))
