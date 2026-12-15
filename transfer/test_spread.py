from itertools import product
import unittest

from transfer.mail import FORK
from transfer.spread import Spread,PLAN


class Check(unittest.TestCase):
    def test_incentive(self):
        for t,law in product(PLAN["tasks"],PLAN["laws"]):
            w=Spread("artificial","long",-6,t,law)
            x,y=w.prices(0)
            for s,z,p,q in FORK:
                def gain(a):
                    future=sum(abs(x*v*(a==p*w.sign)+y*q) for v in (-1,1))/2
                    return a*(x*s+y*z)+future
                desired=w.value(0,s,z,p,q)
                self.assertGreater(gain(desired),gain(-desired))
                shortcut=s if not q and w.sign*p==s else z
                self.assertEqual(desired,shortcut if t=="narrow" else z)
