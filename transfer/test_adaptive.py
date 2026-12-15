"""Synthetic stream equivalence and the same-price replacement case."""
from math import isclose
from random import Random
from unittest import TestCase

from transfer.adaptive import Adaptive
from transfer.contradiction import Amendment,Scan
from transfer.reassign import Transfer


class AdaptiveTests(TestCase):
    def test_same_amount(self):
        w=Adaptive(6,2,2)
        w.links=(Transfer(1,.2,1,0,1,1,2,-1,.2,3),)
        w([0,1,.5,0,1,1])
        quote,=w.decision()["terms"]
        self.assertEqual(quote["partner"],"sensor[3]=0")
        self.assertEqual(quote["replacement"],"sensor[4] at now")
        self.assertTrue(isclose(quote["offered"],.2))

    def test_same_policy(self):
        rng=Random(12)
        a=Adaptive(7,2,3,89)
        b=Amendment(7,2,3,89)
        self.assertIsInstance(a.ledger,Scan)
        last=.5
        for j in range(1024):
            bits=[rng.randrange(2) for _ in range(6)]
            x=bits[:3]+[last]+bits[3:]
            if j:
                b.learn(x)
            act=b.step(x)
            self.assertEqual(a(x),act)
            self.assertEqual(a.links,b.links)
            self.assertEqual(a.decision()["action"],act)
            last=.87 if bits[1]==act else .13
