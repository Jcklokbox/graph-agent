"""Consistency of edits, two price arguments, and the short fit."""
from itertools import product
from unittest import TestCase

from transfer.brief import Recent
from transfer.exchangeback import ExchangeBack,edited,right,uses_extra
from transfer.pivot import CASES
from transfer.reassign import Search
from transfer.station import Link


class ExchangeBackTests(TestCase):
    def test_period(self):
        world=object.__new__(ExchangeBack)
        world.starts=(1,5,9)
        self.assertEqual([world.part(j) for j in (0,4,5,8,9)],[0,0,1,1,2])
        self.assertEqual([uses_extra(law,i) for law in ("unchanged","once","return") for i in range(3)],
                         [0,0,0,0,1,1,0,1,0])

    def test_edits(self):
        for alt,y in product((False,True),(-1,1)):
            s="".join(str(int((right(p,k,u,y,alt) if b else p)>0)) for b,p,k,u in CASES)
            self.assertEqual(edited(s,alt,y),(100,0,100,100))
            self.assertEqual(edited(s,not alt,y),(50,100,100,0))

    def test_short(self):
        import numpy as np
        x=np.random.default_rng(9).choice((-1.,1.),(645,7))
        a=x[:,6].copy()
        y=x[15:,5]*.3+.5
        links=(Link(1,.11,2,0,3,-1),Link(1,-.15,8,1,4,1))
        s,t=Recent(5,1024,16).assess((x,a,y),links)
        z,w=Search(5,1024,16).assess((x[-335:],a[-335:],y[-320:]),links)
        self.assertAlmostEqual(s,z)
        for q,r in zip(t,w,strict=True):
            self.assertEqual(type(q),type(r))
            self.assertAlmostEqual(q.price,r.price)
