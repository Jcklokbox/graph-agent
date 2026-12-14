import pickle
import unittest
from random import Random

from research.follow_agent import FollowAgent, evaluate, revision
from research.life_agent import LifeAgent
from research.return_agent import GRID, PRIOR, Drift


def branch(rows, a, won):
    out = [w * (r if won else 1 - r) for r, w in zip(GRID, rows[a])]
    q = sum(out)
    copy = list(rows)
    copy[a] = tuple(w / q for w in out)
    return q, copy


def optimum(rows, lines, n, observations):
    # Enumerate actions and observation branches directly instead of
    # using the implementation's decomposition into opportunity costs.
    def score(a):
        b, m = lines[a]
        return b + m * sum(p * w for p, w in zip(GRID, rows[a]))

    if observations == 0 or n <= 1:
        return n * max(score(0), score(1))
    values = []
    for a in range(2):
        value = score(a)
        for won in (True, False):
            q, next_rows = branch(rows, a, won)
            value += q * optimum(next_rows, lines, n - 1, observations - 1)
        values.append(value)
    return max(values)


class TestFollow(unittest.TestCase):
    def test_exact_frozen_comparison(self):
        m = Drift(0.02)
        for history in ((), (0, 1, 1), (0, 0, 1, 1, 0, 1, 0)):
            for t, y in enumerate(history):
                m.observe(t % 2, y)
            for lines in (((0, 1), (0, 1)), ((0.45, 0.8), (0.2, 1.3)), ((0.8, 0.4), (0.05, 1.6))):
                rows = m.mass
                for n in (0, 0.5, 1, 2.1, 7, 48):
                    baseline = optimum(rows, lines, n, 1)
                    trials = evaluate(rows, lines)
                    extra = revision(rows, lines, trials, n)
                    for a in (0, 1):
                        value = 0
                        for won in (True, False):
                            q, posterior = branch(rows, a, won)
                            value += q * optimum(posterior, lines, n, 1)
                        computed = n * trials[a].gain + extra[a].correction
                        self.assertAlmostEqual(computed, value - baseline)
                        self.assertGreaterEqual(computed, -1e-12)

    def test_two_successes_can_matter_when_one_cannot(self):
        safe = tuple(float(i == 5) for i in range(len(GRID)))
        rows = PRIOR, safe
        lines = (0, 1), (0, 1)
        trials = evaluate(rows, lines)
        self.assertEqual(trials[0].gain, 0)
        self.assertGreater(GRID[5], trials[0].after_win)
        a, b = revision(rows, lines, trials, 20)
        self.assertGreater(a.correction, GRID[5] - 0.5)
        self.assertAlmostEqual(b.correction, 0)

    def test_the_follow_up_is_not_an_observation(self):
        old, new = LifeAgent(2), FollowAgent(2)
        x, y = (0, 0), (1, 0)
        for t in range(48):
            for m in (old, new):
                m._record(x, t % 2, t % 3 == 0, y)
        saved = pickle.dumps(new)
        a, b = old.offer(x, Random(2)), new.offer(x, Random(2))
        self.assertEqual(a.current, b.current)
        self.assertEqual(a.trials, b.trials)
        self.assertEqual(a.base, b.base)
        self.assertIn("further paid observation", b.explain(0))
        self.assertEqual(saved, pickle.dumps(new))
        self.assertEqual(new.motion.events, 48)
