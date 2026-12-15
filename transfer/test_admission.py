from unittest import TestCase

from transfer.admission import Admit,nominated
from transfer.affine import Parity
from transfer.nearmap import NearMap


class AdmitTests(TestCase):
    def test_rank_and_destinations(self):
        self.assertEqual(nominated(None),())
        m=Parity(4)
        def row(seed):
            x=tuple(1 if seed>>i&1 else -1 for i in range(4))
            a=1 if seed>>4&1 else -1
            m.add(x,a,(x[0]*a,-x[1],1,1 if x[2]==x[3]==1 else -1))
        for i in range(16):
            row(i)
        self.assertEqual(nominated(m),())
        for i in range(16,32):
            row(i)
        self.assertEqual(nominated(m),(0,1))
        m.add((-1,-1,-1,-1),-1,(-1,1,1,-1))
        self.assertEqual(nominated(m),(1,))

    def test_preceding_frame(self):
        a=Admit(4,2,1,17)
        self.assertIs(a.next_price.__func__,NearMap.next_price)
        for n in range(128):
            x=((n>>1)&1,.5,n&1,(n>>2)&1)
            previous=a.short
            a.step(x)
            a.learn(x)
            self.assertIs(a.ledger.recent,previous)
        self.assertIsNotNone(a.ledger.recent)
        self.assertIsNot(a.ledger.recent,a.short)
