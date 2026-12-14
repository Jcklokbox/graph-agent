import unittest

from eval.scripts.quiet_life import TRIPS
from eval.scripts.revision_open import POLICIES, reference


class ReuseTests(unittest.TestCase):
    def test_control_lifetimes_match_encounter_for_encounter(self):
        old = reference(0)
        groups = [{(r.role, r.changed): r.visits for r in old if r.policy == p} for p in POLICIES[:-1]]
        self.assertEqual(groups[0], groups[1])
        self.assertEqual(sum(groups[0].values()), TRIPS)
