"""Two delayed effects under only one or both relative polarities."""
from itertools import product
from random import Random
from unittest import TestCase

from transfer.joint import describe
from transfer.relative import select
from transfer.station import Link


class Contrast(TestCase):
    def prepare(self,paired):
        q=Link(0,0,2,0,1,1),Link(0,0,9,2,3,-1)
        rng=Random(88)
        rows=[]
        for i in range(960):
            x,g,z,h,a=(rng.choice((-1,1)) for _ in range(5))
            if g>0 and h<0 and not paired:
                z=x
            rows.append([bytes(u+1 for u in (x,g,z,h)),a,1.,.5])
        for i,(v,a,_,_) in enumerate(rows):
            x,g,z,h=(r-1 for r in v)
            if g>0 and i+2<len(rows):
                rows[i+2][3]+=.23*x*a*(-1 if h<0 and x==z else 1)
            if h<0 and i+9<len(rows):
                rows[i+9][3]+=.26*z*a
        return describe(rows,16),q

    def test_price(self):
        for paired,pool in product((False,True),repeat=2):
            data,q=self.prepare(paired)
            for items in (q,q[::-1]):
                _,parts=select(data,items,pool)
                first,second=sorted(parts,key=lambda u:u.lag)
                self.assertAlmostEqual(first.quote((1,1,1,-1)),-.23,delta=.01)
                self.assertAlmostEqual(first.quote((1,1,-1,-1)),.23 if paired or not pool else -.23,delta=.01)
                self.assertAlmostEqual(first.quote((1,1,1,1)),.23,delta=.01)
                self.assertAlmostEqual(second.quote((1,1,1,-1)),.26,delta=.01)
