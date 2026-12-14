from unittest import TestCase
from transfer.yard import Yard, aggregate, MEASURES
from occasion import relay
from journey import town


class PriorChecks(TestCase):
    def test_paid_panel_checks(self):
        world = Yard("example:nonrelease","set",0,"field","open")
        row = world.external("two",{})
        self.assertEqual(row,world.external("two",{},row["tapes"]))
        self.assertEqual(row["score"]["turns"],1920)
        row["tapes"][0]["rewards"] = "0"*128
        with self.assertRaises(ValueError):
            world.external("two",{},row["tapes"])

    def test_weighting_is_not_task_frequency(self):
        rows = {task:{key:float(group in town.GROUPS) for key in MEASURES}
                for group,tasks in relay.GROUPS.items() for task in tasks}
        self.assertEqual(aggregate(rows)["all.earned"],1/3)
        rows.pop(next(iter(rows)))
        with self.assertRaises(ValueError):
            aggregate(rows)

    def test_cohort_guard(self):
        with self.assertRaises(ValueError):
            Yard("open:relay-260","reed",263,"relay","open").external("books",{})
