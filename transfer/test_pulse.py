from itertools import product
import unittest

from transfer.lagbook import Account,LagBook,OneLag
from transfer.pulse import Pulse,VECTORS


class Toy(Pulse):
    count=1152


class Impulse(unittest.TestCase):
    def test_process(self):
        for area,task in product(("fast","slow"),("apart","mixed")):
            things=[Toy("unit",area,-5,task,l) for l in ("hold","flip")]
            for w in things:
                a,b=w.delays
                counted=sum(bool(w.inputs[t-a][2] and w.inputs[t-b][3]) for t in range(max(a,b),w.count))
                self.assertEqual(counted==0,task=="apart")
                for k in VECTORS:
                    self.assertEqual(w.effects(w.count-1,k),(0,0))
            x,y=things
            self.assertEqual(x.rolls,y.rolls)
            self.assertEqual(x.inputs,y.inputs)
            for t in (x.cut-1,x.cut):
                for z in VECTORS:
                    u,v=x.effects(t,z)
                    self.assertEqual(y.effects(t,z),(u,v if t<x.cut else -v))

    def test_sufficient(self):
        # True purchase advantage .25 on bit 0 iff bit 1 is positive.
        q=Account(2,((0,1),))
        for _ in range(40):
            for a,s,g in product((1,-1),repeat=3):
                q.add((s,g,s*g),a,1,.25*s*a*(g==1))
        item=max(q.bids(5),key=lambda h:h.strength)
        self.assertEqual((item.lag,item.column,item.gate,item.polarity),(5,0,1,1))
        self.assertAlmostEqual(item.price,.25*160/161)
        self.assertEqual(item.quote([1,-1]),0.)

    def test_innovations(self):
        # Differing immediate feedback cannot enter a fitted recommendation
        # within the 16-position search. Use a refresh after every purchase.
        x,y=LagBook(5,2,4,91),LagBook(5,2,4,91)
        x.block=y.block=1
        for i in range(16):
            self.assertEqual(x.step((1,0,0,1,0)),y.step((1,0,0,1,1)))
            x.learn((1,0,0,1,0))
            y.learn((1,0,0,1,1))
            self.assertEqual(x.steps,int(i==15))
        self.assertNotEqual(x.payments[0].signed,y.payments[0].signed)

    def test_receipts(self):
        w=Toy("synthetic","slow",-6,"mixed","hold")
        for learner in (LagBook,OneLag):
            r=w.external("f",{"f":learner})
            self.assertEqual(w.external("f",{},r["tapes"])["score"],r["score"])
            self.assertGreater(r["score"]["share"],0)
            r["tapes"][1]=str(1-int(r["tapes"][1][0]))+r["tapes"][1][1:]
            with self.assertRaises(ValueError):
                w.external("f",{},r["tapes"])
