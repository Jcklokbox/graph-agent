from math import isclose
from random import Random
import unittest

from transfer.lagbook import Link
from transfer.quotes import fit,exposures,Aligned,Clerk
from transfer.station import Station


class Test(unittest.TestCase):
    def test_paid_contributors(self):
        bank=Aligned(4,1024,8)
        base=Station(4,1024,8)
        rng=Random(11)
        charges=[.5]*(1024+24)
        tape=[]
        for i in range(1024+14):
            signs=tuple(rng.choice((-1,1)) for j in range(4))
            mean=rng.choice((-.75,0.,.75))
            a=1 if rng.random()<(1+mean)/2 else -1
            low=a*signs[0]*(signs[2]<0)
            high=a*signs[1]*(signs[3]>0)
            tape.append((low,high))
            charges[i+3]+=low*.196
            charges[i+6]-=high*.267
            for b in (base,bank):
                b.remember(signs,a-mean,1-mean**2,charges[i])
        prices=sorted(bank.fit(),key=lambda q:q.lag)
        self.assertEqual([q.lag for q in prices],[3,6])
        self.assertEqual([q.strength for q in bank.fit()],[q.strength for q in base.fit()])
        self.assertTrue(isclose(prices[0].price,.196,abs_tol=.001))
        self.assertTrue(isclose(prices[1].price,-.267,abs_tol=.001))
        x,y=exposures(bank.rows,8,prices)
        for j,(row,cash) in enumerate(zip(x,y,strict=True),7):
            self.assertEqual(tuple(row),(tape[j-3][0],tape[j-6][1]))
            self.assertEqual(cash,charges[j])

    def test_support(self):
        b=Aligned(2,64,4)
        for j in range(70):
            b.remember((-1,1),0.,0.,.5)
        with self.assertRaises(ValueError):
            exposures(b.rows,4,(Link(1,.2,3,0,1,1),))

    def test_coincidence(self):
        import numpy as np
        x=np.array([[1,1],[-1,-1]]*32)
        y=.3*x[:,0]+.55
        self.assertTrue(np.allclose(fit(x,y,"joint"),[19.2/129]*2))
        self.assertTrue(np.allclose(fit(x,y,"separate"),[19.2/65]*2))

    def test_actor(self):
        a=Clerk(4,2,3,19)
        rng=Random(1671)
        for i in range(800):
            x=tuple(rng.randint(0,1) for i in range(3))
            cmd=a.step((*x,.5))
            a.learn((*x,.1+.8*(cmd==x[1])))
        link,=a.links
        self.assertEqual((link.column,link.lag,link.polarity),(1,0,0))
        self.assertAlmostEqual(link.price,.4,delta=.001)
