from unittest import TestCase

from transfer.pruning import AllReach,AllNear,PLAN
from transfer.visible import Reach
from transfer.nearmap import NearMap


class SearchTests(TestCase):
    def test_same_fee(self):
        self.assertEqual(PLAN["domain"],"renovate")
        self.assertEqual(len(PLAN["calendars"]),4)
        for old,new in ((Reach,AllReach),(NearMap,AllNear)):
            self.assertTrue(new.bank.action)
            self.assertTrue(old.bank.action)
            self.assertFalse(old.bank.budget_only)
            self.assertTrue(new.bank.budget_only)
            self.assertIs(new.next_price,old.next_price)
            self.assertIs(new.bank.fit,old.bank.fit)
