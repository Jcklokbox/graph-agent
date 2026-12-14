import unittest

from eval.scripts.life_replay import NEW


class TestChoiceRule(unittest.TestCase):
    def test_age_competitors_learn_identically_from_same_history(self):
        agents = [kind(2, seed=3) for kind in NEW.values()]
        x, y = (0, 0), (1, 0)
        for t in range(32):
            z = x if t % 5 == 0 else y
            for a in agents:
                a._record(z, t % 2, t % 3 == 0, y)
        off, all_steps, local = (a.offer(x) for a in agents)
        self.assertEqual(off.returns, 0)
        self.assertGreater(all_steps.returns, local.returns)
        self.assertGreater(local.returns, 0)
        for alternate in (off, all_steps):
            self.assertEqual(alternate.trials, local.trials)
            self.assertEqual(alternate.current, local.current)
            self.assertEqual(alternate.base, local.base)
        self.assertEqual(off.scores, local.base)
