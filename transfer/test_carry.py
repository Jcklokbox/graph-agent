import unittest
from random import Random

from transfer.stamp import Stamp
from transfer.carry import Hold,HoldNow,HoldNext,matrix,Quotes
from transfer.sequence import Site


class Usual(Quotes):
    immediate=future=False


class Original(Stamp):
    factory=Usual


class CarryTests(unittest.TestCase):
    def test_standard_matches_every_step(self):
        a=Stamp(5,4,2,13)
        b=Original(5,4,2,13)
        rng=Random(58)
        x=(1,0,.5,0,1)
        for i in range(384):
            self.assertEqual(a.step(x),b.step(x))
            self.assertEqual(a.quote,b.quote)
            self.assertEqual(a.selected,b.selected)
            self.assertEqual(a.billing,b.billing)
            x=(0,rng.randrange(2),rng.random(),1,rng.randrange(2))
            a.learn(x)
            b.learn(x)

    def test_sparse_conditional_keeps_a_price(self):
        site=Site(3)
        site.observe(0,.4)
        site.observe(1,.1)
        for i in range(8):
            site.observe(0,.25)
            site.observe(2,.95)
            site.observe(1,.95)
        ordinary,prices=site.rates()
        actual=matrix(site,ordinary)
        self.assertLess(actual[0][1],prices[0][1])
        self.assertEqual(actual[0][0],ordinary[0])
        self.assertEqual(actual[0][1],(.1+ordinary[1])/2)
        self.assertEqual(actual[0][2],prices[0][2])

    def test_account_factory(self):
        for cls in (Hold,HoldNow,HoldNext):
            p=cls(3,2,2,1)
            for x in ((1,0,.5),(0,0,.3),(1,0,.2)):
                p.step(x)
                p.learn(x)
            self.assertEqual(len(p.pages[1,0].ledger),2)
            self.assertTrue(all(type(r) is cls.factory for r in p.pages[1,0].ledger.values()))
