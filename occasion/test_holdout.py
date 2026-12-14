from itertools import product
from unittest import TestCase

from occasion import holdout, relay


class Admission(TestCase):
    def test_slots_are_not_interchanged(self):
        # Synthetic scores rather than any of the 60 unopened bundles.
        fake = {}
        for p, i, h in product(relay.REGIONS, range(relay.COUNT), holdout.ROSTER):
            value = 80 if h == "supported" else 35 if h == "crossing" else 60
            rows = {}
            for scenes in relay.GROUPS.values():
                for s in scenes:
                    row = {k: value for k in relay.METRICS}
                    row.update(
                        target_effect=40,
                        side_effect=0,
                        joint=35,
                        delay=5,
                        other_hold=90,
                        road=60 if s == "road" else 0,
                        shop=60 if s == "shop" else 0,
                    )
                    rows[s] = row
            fake[p, i, h] = rows
        report = holdout.repeat_protocol(fake)
        self.assertEqual(len(report["tests"]), 13)
        self.assertTrue(report["passed"])
        self.assertEqual(report["scores"]["all"]["supported"]["earned"]["mean"], 80)
        self.assertEqual(report["difference"]["all"]["crossing"]["earned"]["mean"], 45)
        self.assertEqual(report["cases"]["lure"]["supported"]["mean"], 80)
        self.assertEqual(report["cases"]["lure"]["crossing"]["mean"], 35)
        # Bad tail must still fail despite the clear whole-life advantage.
        for (p, i, h), detail in fake.items():
            if h == "supported":
                for s in relay.GROUPS["travel"]:
                    detail[s]["post_changed"] = 50
        changed = holdout.repeat_protocol(fake)
        self.assertFalse(changed["passed"])
        self.assertFalse(changed["tests"]["preserve:travel"])

    def test_no_previous_tapes(self):
        for j in (0, 19, 40):
            with self.assertRaises(ValueError):
                holdout.play("reed", j, "supported")
        self.assertNotIn("supported", relay.METHODS)
