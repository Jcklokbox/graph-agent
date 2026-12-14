from unittest import TestCase
from transfer.geometry import Geometry, collapse
from transfer.world import Mirror


class FixedAction:
    def __init__(self, n, k, v, seed):
        self.v = v
        self.frames = []
        self.previous = None

    def step(self, x):
        if self.previous is not None and x != self.previous:
            raise ValueError("Inconsistent observation")
        self.frames.append(x[:self.v]+x[self.v+1:])
        return 0

    def learn(self, y):
        self.previous = y


class Sanity(TestCase):
    def make(self, law):
        return Mirror("test-only", "clay", 1, "destination", law)

    def test_exact_sensor_twins_and_different_bills(self):
        histories = []
        for law in ("free","here","joint"):
            w = self.make(law)
            t, _ = w.play(FixedAction)
            histories.append((w.trials[0].frames, t[0][1]))
        self.assertEqual(histories[0][0], histories[1][0])
        self.assertEqual(histories[0][0], histories[2][0])
        self.assertNotEqual(histories[0][1], histories[1][1])
        self.assertNotEqual(histories[0][1], histories[2][1])

    def test_origins_and_readonly_intervention(self):
        x = self.make("free")
        y = self.make("free")
        self.assertEqual(x.play(FixedAction), y.play(FixedAction, probe=True))
        self.assertEqual(x.field.pair(build=FixedAction), self.make("still").play(FixedAction))
        self.assertEqual(len(y.details), 3)
        self.assertTrue(all(c["sides"][0]["best"] == c["sides"][1]["best"] for c in y.details))
        z = self.make("joint")
        z.play(FixedAction, probe=True)
        self.assertTrue(all(c["sides"][0]["best"] != c["sides"][1]["best"] for c in z.details))

    def test_compression_is_blind_to_name_and_order(self):
        self.assertEqual(collapse([(1,0,1), (0,0,1), (1,1,0), (0,1,0)]), 0)
        self.assertIsNone(collapse([(0,0),(0,1),(1,0),(1,1)]))

    def test_paid_reindex_preserves_counts(self):
        agent = Geometry(4,2,1,51)
        actions = []
        seq = [(i%2,.6,i//2%2,i//2%2) for i in range(65)]
        for x,y in zip(seq,seq[1:]):
            actions.append(agent.step(x))
            agent.learn(y)
        self.assertEqual(agent.drop,0)
        self.assertEqual(agent.model.events,64)
        self.assertEqual([sum(s.count[a] for s in agent.model.sites.values()) for a in range(2)],
                         [actions.count(k) for k in range(2)])
