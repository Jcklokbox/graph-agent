from itertools import product
import unittest

from transfer.spark import Spark
from transfer.counted import Counted
from transfer.circuit import Circuit


class Short(Spark):
    count=1536


class Gate(unittest.TestCase):
    def test_matching(self):
        for t,l in product(("straight","inverted"),("carry","trick")):
            a,b=(Short("unit","long",-1,f"{x}_{t}",l) for x in ("clean","noisy"))
            self.assertEqual(a.cut,b.cut)
            self.assertEqual(a.errors,b.errors)
            self.assertTrue(a.changed)
            self.assertNotIn(a.cut-1,a.changed)
            state=a.start
            for j in range(a.count):
                x=a.advance(j,1,state)
                y=b.advance(j,1,state)
                self.assertEqual(x!=y,j in b.changed)
                self.assertEqual(x[1:],y[1:])
                state=x
            for c in (a,b):
                r=c.external("x",{"x":Counted})
                self.assertEqual(c.external("x",{},r["tapes"])["score"],r["score"])
