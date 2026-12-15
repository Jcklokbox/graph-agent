from itertools import product
from unittest import TestCase

from transfer.coherent import direction
from transfer.joint import describe
from transfer import test_joint


class Signs(TestCase):
    def test_fit(self):
        sample=test_joint.MenuTests()
        sample.setUp()
        data=describe(sample.r,16)
        for pair in (sample.links,sample.links[::-1]):
            _,result=direction(data,pair)
            q,r=sorted(result,key=lambda w:w.lag)
            self.assertEqual(q.together,-q.price)
            self.assertEqual(r.together,r.price)
            for x,g,y,h in product((-1,1),repeat=4):
                self.assertAlmostEqual(q.quote((x,g,y,h)),.2*x*h*(g>0),delta=.005)
                self.assertAlmostEqual(r.quote((x,g,y,h)),.25*y*(h<0),delta=.005)
