"""Forecast coverage, lagged availability, no evaluator-dependent addresses."""
from copy import deepcopy
from unittest import TestCase

from transfer.visible import Preview,preview
from transfer.postal import Map


class PreviewTests(TestCase):
    def test_precondition(self):
        w=Map(6,64)
        w.edges=(
            ((1,1),(2,-1)),
            ((4,1),),
            ((16,1),(32,1)),
            ((4096,1),(8192,-1)),
            ((5,1),(6,-1),(9,-1),(10,1)),
            ())
        self.assertEqual(preview(w),(0,4))
        w.notes[4]=True
        self.assertEqual(preview(w),(0,))

    def test_copy(self):
        a=Preview(6,2,3,9)
        b=deepcopy(a)
        self.assertIs(a.map,a.ledger.mapping)
        self.assertIs(b.map,b.ledger.mapping)
        self.assertIsNot(a.ledger.mapping,b.ledger.mapping)
