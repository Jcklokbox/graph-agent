import unittest

from eval.scripts.revision_life import POLICIES, TRIPS, display, reference, trial


class LifeTests(unittest.TestCase):
    def test_reference_is_a_whole_previous_life_and_duplicate_rows_fail(self):
        old = reference(0)
        self.assertEqual(len(old), 8)
        self.assertEqual(sum(r.visits for r in old), TRIPS)
        self.assertTrue(all(r.policy == POLICIES[0] for r in old))
        with self.assertRaises(ValueError):
            display(old + old)

    def test_excluded_example_visits_every_role_using_the_same_actor(self):
        rows = trial(5, "revise", start=1308000)
        self.assertEqual(len(rows), 8)
        self.assertEqual(sum(r.visits for r in rows), TRIPS)
        self.assertTrue(all(0 <= r.successes <= r.selected <= r.visits for r in rows))
