from copy import deepcopy
from random import Random
import unittest

from transfer.bearer import Bearer,Carrier
from transfer.compact import FoldedBearer,FoldedCarrier,Signs,CombinedBills
from transfer.crown import RoleAccount
from transfer.race import Page
from transfer.stamp import Letter,lead


class Factoring(unittest.TestCase):
    def check(self,x,y):
        self.assertEqual(x.best,y.best)
        self.assertEqual(x.fee,y.fee)
        self.assertEqual(vars(x.pooled),vars(y.pooled))
        for a,b in zip(x.rows,y.rows,strict=True):
            for u,v in zip(a,b,strict=True):
                self.assertEqual(vars(u),vars(v))

    def test_many_signs(self):
        rng=Random(565)
        for width in (0,1,2,11,77,240):
            x,y=Page(3,width),Signs(3,width)
            for t in range(76):
                bits=[(i+t)%2==0 if t<28 else rng.random()<.5 for i in range(width)]
                offer=rng.randrange(3),rng.choice((.1,.5,.6,0.,1.))
                x.learn(bits,*offer)
                y.learn(bits,*offer)
                self.check(x,y)
                if t==20:
                    self.assertEqual(len(y.groups),min(width,1))
            self.assertEqual(len(y.groups),width)
            self.assertEqual(len({id(q) for q in y.rows}),width)

    def test_unopened_siblings(self):
        rng=Random(414)
        x,y=Letter(3,21,RoleAccount),CombinedBills(3,21,RoleAccount)
        first=y.ledger[None]
        for t in range(85):
            bits=[rng.randrange(2) for _ in range(21)]
            a=rng.randrange(3)
            trip=[(i,rng.randrange(2) if t>36 else .35) for i in range(8-int(t>20))]
            if t>70:
                trip=trip[2:]
            for q in (x,y):
                q.due=a,.35,bits
                q.close(trip,True)
            self.assertIs(y.ledger[None],first)
            self.assertEqual(x.origin,y.origin)
            self.assertEqual(list(x.ledger),list(y.ledger))
            if t<37:
                self.assertEqual(len(set(y.ledger.values())),1)
            elif t>55:
                self.assertEqual(len(set(y.ledger.values())),len(y.ledger))
            for k,p in x.ledger.items():
                self.assertEqual(p.quote(bits,True,True),y.ledger[k].quote(bits,True,True))
                self.assertEqual(lead(p.trial),lead(y.ledger[k].trial))

    def test_paid_stream(self):
        for wide,narrow in ((Bearer,FoldedBearer),(Carrier,FoldedCarrier)):
            rng=Random(80)
            a,b=(x(4,3,3,70) for x in (wide,narrow))
            x=(1,1,1,.5)
            for i in range(310):
                self.assertEqual(a.step(x),b.step(x))
                self.assertEqual(a.resolution,b.resolution)
                x=(*(rng.randrange(2) for _ in range(3)),rng.choice((0.,.5,1.)))
                a.learn(x)
                b.learn(x)
                if i==220:
                    b=deepcopy(b)
            self.assertEqual(a.replies,b.replies)
