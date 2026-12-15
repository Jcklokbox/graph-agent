"""Synthetic alignment, no matching identities or historical schedules."""
from itertools import product
from random import Random
from unittest import TestCase

from transfer.joint import describe,exposure,propose
from transfer.lagbook import Link
from transfer.quotes import exposures


class MenuTests(TestCase):
    def setUp(self):
        rng=Random(97)
        self.links=Link(0,0,1,0,1,1),Link(0,0,7,2,3,-1)
        self.r=[]
        for j in range(640):
            bits=tuple(rng.choice((-1,1)) for _ in range(4))
            act=rng.choice((-1,1))
            self.r.append([bytes(v+1 for v in bits),act,1,.5])
        for j,(v,a,_,_) in enumerate(self.r):
            x,g,y,h=(b-1 for b in v)
            if j+1<len(self.r) and g>0:
                self.r[j+1][3]+=.20*x*a*(1 if h>0 else -1)
            if j+7<len(self.r) and h<0:
                self.r[j+7][3]+=.25*y*a

    def test_payment(self):
        import numpy as np
        data=describe(self.r,16)
        marks=exposure(*data[:2],len(data[2]),self.links)
        old,real=exposures(self.r,16,self.links)
        np.testing.assert_equal(real,data[2])
        np.testing.assert_equal(marks[:,:2],old)
        np.testing.assert_allclose(marks@np.array([.2,.25,-.40,0.]),data[2]-.5,atol=1e-14)

    def test_interaction(self):
        data=describe(self.r,16)
        plain,_=propose(data,self.links,False)
        score,(q,w)=propose(data,self.links,True)
        self.assertGreater(score,plain)
        for x,g,y,h in product((-1,1),repeat=4):
            self.assertAlmostEqual(q.quote((x,g,y,h)),.20*x*h*(g>0),delta=.012)
            self.assertAlmostEqual(w.quote((x,g,y,h)),.25*y*(h<0),delta=.012)
