import unittest

from eval.scripts.return_together import State, Tape, pair, play


class FixedAction:
    def __init__(self, u):
        self.u = u
        self.seen = []

    def step(self, x):
        self.seen.append(x)
        return self.u

    def learn(self, y):
        self.seen.append(y)


class CombinedTests(unittest.TestCase):
    def test_only_the_action_that_improved_can_expose_the_fork(self):
        for rate in (0.80, 0.95):
            with self.subTest(rate=rate):
                self.check_rate(rate)

    def test_require_a_real_preference_change(self):
        for rate in (0.35, 0.65, 1.01):
            with self.assertRaises(ValueError):
                pair(0, "off", None, better_rate=rate)

    def check_rate(self, rate):
        tape = Tape(0, start=2053000)
        x = (*tape.rounds[0].frames[0], 0.5)
        for u in (0, 1):
            a = State(FixedAction(u), x)
            b = State(FixedAction(u), x)
            play(a, tape, range(16), 0, post=True)
            play(b, tape, range(16), 0, post=True, alternative=rate)
            self.assertEqual(a.steps, b.steps)
            self.assertEqual(a.post, a.steps - 32)
            self.assertEqual(a.direct + b.direct, a.post)
            self.assertEqual(a.delayed, b.delayed)
            self.assertEqual(a.earned - a.post_earned, b.earned - b.post_earned)
            if u == 0:
                self.assertEqual(a.agent.seen, b.agent.seen)
            else:
                extra = sum(0.35 <= z < rate for r in tape.rounds[:16] for z in r.coins[1:-1])
                self.assertGreater(extra, 0)
                self.assertEqual(b.earned - a.earned, extra)
