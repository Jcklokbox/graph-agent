import pickle
import unittest

from eval.scripts.return_now import continue_from
from research.return_agent import ReturnAgent


class InterventionTests(unittest.TestCase):
    def test_deferral_is_one_action_and_cannot_see_untested_rate(self):
        a = ReturnAgent(2, 19)
        x = (1, 0, 0.5)
        for t in range(10):
            a.step(x)
            x = (*x[:2], t % 2)
            a.learn(x)
        incumbent = 1 - a.step(x)
        before = pickle.dumps(a)
        # A .50 draw fails on .35, succeeds on both .65 and .95.
        # With one coin there can be no later intervention.
        for changed in (False, True):
            self.assertEqual(continue_from(a, incumbent, changed, True, [0.5]), (1, 0, 0))
            self.assertEqual(continue_from(a, incumbent, changed, False, [0.5]), (int(changed), 0, 0))
        # Outside the distinguishing interval, the two worlds must agree.
        for defer in (False, True):
            coins = [0.01, 0.99, 0.02, 0.98, 0.12, 0.98]
            self.assertEqual(
                continue_from(a, incumbent, False, defer, coins),
                continue_from(a, incumbent, True, defer, coins),
            )
        self.assertEqual(before, pickle.dumps(a))
