"""Hand checks for honest intervention and a single stream of paid feedback."""

import unittest

from journey.linked import LinkedAgent
from journey.roads import PRACTICE
from journey.town import INTERLEAVED, Town


class IntegrationChecks(unittest.TestCase):
    def setUp(self):
        self.g = Town("sandbox", 3, "street", PRACTICE["bare"])

    def test_independent_bill_effects(self):
        g = self.g
        g.base.draws = tuple(((0.5,),) for _ in g.base.draws)

        class ChooseAlternative:
            def __init__(self, d, n, v, seed):
                self.i = 0

            def step(self, x):
                kind, f = g.jobs[self.i]
                self.i += 1
                if kind == "road":
                    return g.base.routing[f].index(1)
                if kind == "shop":
                    return next(a for a in range(2) if g.order(f, a)[0] == 1)
                return 0

            def learn(self, y):
                pass

        tapes, original = g.cases(make=ChooseAlternative)
        self.assertEqual((tapes, original), g.cases(saved=tapes))
        h = g.spec.horizon
        takeoff = 0
        self.assertEqual(set(tapes), {"steady", *INTERLEAVED})
        for t, (kind, _) in enumerate(g.jobs[:h]):
            if kind == "road":
                takeoff = t
            road = kind == "settle" and takeoff >= g.base.cut
            shop = kind == "shop" and t >= g.base.cut
            for label, earned in (
                ("steady", False),
                ("road", road),
                ("shop", shop),
                ("both", road or shop),
            ):
                self.assertEqual(tapes[label][h + t], str(int(earned)))
        broken = dict(tapes)
        broken["both"] = broken["both"][:-1]
        with self.assertRaises(ValueError):
            g.cases(saved=broken)

    def test_relabeling_opaque_sensors_preserves_paid_choices(self):
        a = Town("public", 1234, "street", PRACTICE["bare"])
        b = Town("public", 1234, "street", PRACTICE["bare"])
        b.base.frames = tuple((1 - k, i, 1 - j) for i, j, k in b.base.frames)
        b.base.position = (b.base.position + 1) % 4
        self.assertEqual(a.cases(make=LinkedAgent), b.cases(make=LinkedAgent))

    def test_no_counterfactual_learning(self):
        agent = LinkedAgent(4, 2, 3)
        home = (0, 0, 0)
        x = (*home, 0.5)
        replacements = 0
        paid = 0

        def observe(x, y, a):
            self.assertEqual(agent.motor.pending, (x[:3], a))
            self.assertEqual(agent.pending[:2], agent.motor.pending)
            self.assertEqual(agent.last_decision.action, a)
            self.assertIn(str(a), agent.last_decision.explain())
            agent.learn(y)
            self.assertEqual(agent.motor.trail[-1], (x[:3], a, y[-1]))
            self.assertIsNone(agent.pending)
            self.assertIsNone(agent.motor.pending)
            self.assertEqual(agent.motor.t, agent.events)

        for i in range(80):
            a = agent.step(x)
            replacements += int(a != agent.last_decision.ordinary.action)
            wall = (0, 0, 1, 0.5)
            observe(x, wall, a)
            goal = (1, a, 0, 0.5)
            observe(wall, goal, agent.step(wall))
            x = (*home, 0.6 if not a else 0.95 if i >= 30 else 0.1)
            observe(goal, x, agent.step(goal))
            paid += 3
        self.assertGreater(replacements, 0)
        self.assertEqual(paid, agent.events)
        with self.assertRaises(RuntimeError):
            agent.learn(x)
        with self.assertRaises(ValueError):
            agent.step((1, 1, 1, 0.5))
        agent.step(x)
        with self.assertRaises(RuntimeError):
            agent.step(x)

    def test_no_intervention_when_no_road_or_lag_exists(self):
        from graph_agent.revisit import RevisitAgent

        a, b = LinkedAgent(2, 3, 1), RevisitAgent(2, 3, 1)
        x = (0, 0.5)
        for t in range(160):
            choice = a.step(x)
            self.assertEqual(choice, b.step(x))
            self.assertIsNone(a.last_decision.motor)
            x = (0, float(choice == int(t > 80)))
            a.learn(x)
            b.learn(x)


if __name__ == "__main__":
    unittest.main()
