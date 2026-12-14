import unittest

from eval.scripts.effect_outcomes import KINDS, correct_split, payoff, run
from research.outcome_agent import GAP, QUESTIONS


class TestLabels(unittest.TestCase):
    def test_scored_group_is_the_true_effect_under_both_action_labels(self):
        for kind in KINDS:
            for a in (0, 1):
                mask = correct_split(kind, a)
                self.assertIn(mask, QUESTIONS)
                classes = {}
                for u in (0, 1):
                    for y in (0, 1):
                        for long in (False, True):
                            rates = tuple(payoff(kind, v, u == a, y, long) for v in (False, True))
                            z = long if mask is GAP else mask[2 * u + y]
                            self.assertEqual(classes.setdefault(z, rates), rates)
                self.assertNotEqual(classes[0], classes[1])

    def test_equal_observations_cannot_reveal_the_role(self):
        tape = [(3, 0.0), (7, 0.0), (3, 0.999)] * 6
        rows = [run(0, k, "mark", 7, 1, tape) for k in ("spent", "mistake", "touch")]
        self.assertEqual(len({(r.earned, r.after_a, r.after_b) for r in rows}), 1)
