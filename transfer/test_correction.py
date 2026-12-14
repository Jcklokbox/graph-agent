from itertools import product
import unittest

from transfer.circuit import Rule
from transfer.correction import Revise,Retreat,Wait,Horizon,exception
from transfer.payback import loss,windows
from transfer.test_bargain import Mini


class Edit(unittest.TestCase):
    def test_separation(self):
        r=Rule(1,0,True,((1,1),))
        rows=[((u,1,-1,w),a,(a*u,)) for u,w,a in product((-1,1),repeat=3)]*3
        self.assertIsNone(exception(rows,0,r,1,True))
        rows.append(((1,1,1,-1),1,(-1,)))
        v=exception(rows,0,r,1,True)
        self.assertEqual(v.predict((-1,1,1,1),-1),-1)
        self.assertEqual(v.predict((-1,1,-1,1),-1),1)
        self.assertIsNone(v.predict((-1,1,None,1),-1))
        self.assertIsNone(v.predict((-1,-1,1,1),-1))
        self.assertIsNone(exception(rows,0,r,4,True))
        self.assertIsNone(exception(rows,0,r,1,False).predict((-1,1,1,1),1))
        rows.append(((1,1,1,-1),1,(1,)))
        self.assertIsNone(exception(rows,0,v,1,True))

    def test_informative_observation(self):
        for law in ("carry","trick"):
            w=Mini("test","short",-9,"inverted",law)
            for a in (-1,1):
                first=w.advance(w.cut,a,w.start)
                self.assertEqual(first[1],int(a==w.stream[w.cut][0][2])^(law=="trick"))
            self.assertTrue(all(t>w.cut for t in windows(w)["before"]))

    def test_physical(self):
        for learner in (Revise,Retreat,Wait,Horizon):
            w=Mini("test","long",-5,"straight","trick")
            row=w.external("stub",{"stub":learner})
            self.assertEqual(w.external("stub",{},row["tapes"])["score"],row["score"])
            total=sum(loss(w,i,2*int(row["tapes"][0][i])-1) for i in w.events)
            self.assertEqual(total/len(w.events),row["score"]["loss"])
