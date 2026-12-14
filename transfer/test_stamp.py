import unittest
from random import Random

from transfer.stamp import Letter, Stamp, NoEarly
from transfer.weave import Weave


class ShortCheck(NoEarly):
    delayed=False


class EnvelopeTests(unittest.TestCase):
    def test_degenerate_case_matches_weave(self):
        rng=Random(22)
        before,after=Weave(5,4,3,2),ShortCheck(5,4,3,2)
        x=(0,1,0,.5,1)
        for t in range(450):
            self.assertEqual(before.step(x),after.step(x))
            self.assertEqual(before.quote,after.quote)
            self.assertEqual(before.selected,after.selected)
            x=tuple(rng.randrange(2) if j!=3 else rng.random() for j in range(5))
            before.learn(x)
            after.learn(x)

    def test_every_trip_or_reject(self):
        page=Letter(3,0)
        k,x=(1,0),(0,1)
        for t in range(60):
            page.due=t%2,.5,[]
            page.close([(x,.5),(k,float(t%2)),(k,float(1-t%2))],True)
        self.assertEqual(page.origin,k)
        self.assertEqual(page.closed,60)
        self.assertEqual(page.ledger[k].trial.pooled.n,[31.,31.,1.])
        self.assertEqual(page.ledger[k].trial.pooled.pay,[.5,30.5,.5])
        page.due=1,.5,[]
        page.close([(x,.5)],True)
        self.assertNotIn(k,page.ledger)
        self.assertIsNone(page.origin)
        page.due=1,.5,[]
        page.close([(k,1.)],True)
        self.assertEqual(set(page.ledger),{None})

    def test_first_vs_last(self):
        u,v,w=(0,0),(0,1),(1,1)
        p=Stamp(3,2,2,1)
        p.pairs=((u,v),)
        for word in (w,u,v):
            p.record(word,0,.5,p.open(word)[1])
        _,bits=p.open(w)
        self.assertEqual(bits,[False,True])
        self.assertEqual(set(p.pages[w].ledger),{None,u,v})
        p.record(w,0,.5,bits)
        _,empty=p.open(w)
        self.assertEqual(empty,[False,False])
        self.assertEqual(set(p.pages[w].ledger),{None})
