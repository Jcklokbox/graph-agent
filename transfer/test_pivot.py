"""Artificial fitted switches and oracle checks with no study histories."""
from itertools import product
from random import Random
from unittest import TestCase

from transfer.joint import describe,least
from transfer.pivot import CASES,Pivot
from transfer.reassign import Transfer,reassign,race
from transfer.station import Link


class SwitchTests(TestCase):
    def test_ridge(self):
        import numpy as np
        rng=np.random.default_rng(14)
        x=rng.normal(size=(64,4))
        b=rng.normal(size=64)
        y=rng.random(64)
        scores,p,q=race(x,b,y)
        for i in range(4):
            v,w=least(np.column_stack((x[:,i],b)),y)
            self.assertAlmostEqual(scores[i],v)
            self.assertAlmostEqual(p[i],w[0])
            self.assertAlmostEqual(q[i],w[1])

    def test_swap(self):
        links=Link(0,0,2,0,1,1),Link(0,0,9,2,3,-1)
        rng=Random(4)
        rows=[]
        for i in range(960):
            x,g,z,h,u,a=(rng.choice((-1,1)) for _ in range(6))
            rows.append([bytes(v+1 for v in (x,g,z,h,u)),a,1.,.5])
        for i,(v,a,_,_) in enumerate(rows):
            x,g,z,h,u=(r-1 for r in v)
            if g>0 and i+2<len(rows):
                rows[i+2][3]+=.23*a*(-u if h<0 else x)
            if h<0 and i+9<len(rows):
                rows[i+9][3]+=.26*z*a
        data=describe(rows,16)
        for pair in (links,links[::-1]):
            score,parts=reassign(data,pair,5,False)
            q,w=sorted(parts,key=lambda x:x.lag)
            self.assertIsInstance(q,Transfer)
            self.assertEqual(q.alternative,4)
            self.assertLess(q.together,0)
            self.assertGreater(score,reassign(data,pair,5,True)[0])
            for x,g,z,h,u in product((-1,1),repeat=5):
                self.assertAlmostEqual(q.quote((x,g,z,h,u)),.23*(g>0)*(-u if h<0 else x),delta=.01)

    def test_forks(self):
        w=object.__new__(Pivot)
        w.tickets=[0]
        w.stream=[(1,1,1,1,-1,1,0)]
        for law in ("add","other","against"):
            w.law=law
            values="".join(str(int(p*(w.source(k,u,True) if b else 1)>0)) for b,p,k,u in CASES)
            self.assertEqual(w.edited(values),dict(edits=100,sensitive=100,unused=0,sole=100,both=100))
