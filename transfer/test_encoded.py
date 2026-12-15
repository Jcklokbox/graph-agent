from unittest import TestCase

from transfer.encoded import Encoded
from transfer.postal import Map
from transfer.switchboard import CASES
from transfer.visible import preview


class EncodedTest(TestCase):
    def test_factored(self):
        w=object.__new__(Encoded)
        w.order=tuple(range(13))
        w.signs=(1,)*13
        w.v=13
        bits=set()
        for b,p,k,u,c in CASES:
            x=w.display((0,0,1,1,1),(1,b,p,k,-1,1,0),u,c,.5)
            self.assertEqual((2*x[12]-1)*(2*x[6]-1),c)
            bits.add(x)
        self.assertEqual(len(bits),32)

    def test_filter(self):
        m=Map(2,16)
        m.edges=(((1,1),(2,-1)),((5,1),(6,-1),(9,-1),(10,1)))
        self.assertEqual(preview(m),(0,1))
        self.assertEqual(preview(m,True),(0,))
