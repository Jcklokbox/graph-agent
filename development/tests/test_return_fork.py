import unittest
from random import Random

from eval.scripts.return_fork import START, actor
from eval.scripts.revision_probe import WORLDS, history
from research.return_agent import ReturnAgent


class ForkTests(unittest.TestCase):
    def test_return_credit_can_reverse_a_strict_choice_before_the_outcome(self):
        rng = Random(1850000)
        agent = ReturnAgent(2, seed=rng.getrandbits(32))
        x = (0, 1, 0.5)
        for t in range(160):
            u = agent.step(x)
            d = agent.last_decision.offer
            if d.base[1 - u] > d.base[u] + 1e-9:
                self.assertGreater(d.scores[u], d.scores[1 - u])
                self.assertGreater(d.credit[u], d.credit[1 - u])
                self.assertEqual(agent.motion.events, t)
                break
            x = (*x[:2], int(rng.random() < (0.65 if u else 0.35)))
            agent.learn(x)
        else:
            self.fail("No decision depended on trial value")

    def test_twin_prefixes_and_probe_controls(self):
        for p in ("draw", "local", "return"):
            rows = history(0, p, start=START + 1000, factory=actor)
            self.assertEqual(tuple(r.world for r in rows), WORLDS)
            self.assertEqual(rows[-1].trained, rows[-3].trained)
            self.assertEqual(rows[-1].prior, rows[-3].prior)
        with self.assertRaises(ValueError):
            actor(2, 1, "other")
