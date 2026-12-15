"""Tiny readout checks; no new paid lives."""
from unittest import TestCase
from random import Random

from transfer.shadow import LogCoin,Readout,short
from transfer.tour import VISITS
from transfer.freight import Freight


class ShadowTest(TestCase):
    def test_same(self):
        a=Readout(13,2,3,13)
        a.rng=LogCoin(13)
        other=Freight(13,2,3,13)
        coin=Random(9)
        def x(p):
            r=[coin.randrange(2) for _ in range(12)]
            r.insert(3,p)
            return r
        frame=x(.5)
        for i in range(260):
            self.assertEqual(a.step(frame),other.step(frame))
            self.assertEqual(a.last_decision,other.last_decision)
            frame=x(i%2)
            a.learn(frame)
            other.learn(frame)

    def test_chosen(self):
        for name in VISITS:
            seq=list(short(1,name,"01"*64))
            self.assertEqual(len(seq),128)
            self.assertTrue(all(len(x)==12 for x,y,z in seq))
            self.assertGreaterEqual(sum(t and y is not None for x,y,t in seq),16)
