"""Exhaustive checks of the new physical command effect on an open offer."""
from unittest import TestCase

from transfer.agency import Agency
from transfer.postal import Map
from transfer.switchboard import CASES,source,edited
from transfer.visible import preview


class AgencyTest(TestCase):
    def test_prices(self):
        w=object.__new__(Agency)
        for controlled in (False,True):
            w.controlled=controlled
            for law in ("same","positive","negative"):
                def best(b,p,k,u,c):
                    due=24*source(law,k,u,w.later(c,p)) if b else 24
                    return p if due>0 else -p
                answers="".join(str(int(best(*r)>0)) for r in CASES)
                data=edited(answers,law,1,w)
                self.assertEqual(data["clash"],100)
                self.assertEqual(data["paired_conflict"],100)
                self.assertEqual(data["paired_agree"],100)
                self.assertEqual(data["changed_conflict"],0 if controlled and law!="same" else 100)
                self.assertEqual(data["false"],0)

    def test_action_input(self):
        m=Map(1,16)
        m.edges=(((5,1),(6,-1),(9,-1),(10,1)),)
        self.assertEqual(preview(m),())
        self.assertEqual(preview(m,action=True),(0,))
