from itertools import product
import unittest

from transfer.agreement import Concord,Parallel,Totals,side,comparable
from transfer.ballot import Ballot,SharedAnswer,PrivateBallot
from transfer.compact import Signs
from transfer.union import Union


class Toggle:
    def __init__(self,n,k,v,seed):
        self.index=v
        self.pending=False
        self.k=0

    def step(self,x):
        if self.pending:
            raise ValueError("Missing settlement")
        self.pending=True
        self.k^=1
        return self.k

    def learn(self,x):
        if not self.pending:
            raise ValueError("Missing offer")
        self.pending=False


class Questions(unittest.TestCase):
    def test_sign(self):
        q=Signs(2,3)
        for _ in range(26):
            for a,b in product(range(2),repeat=2):
                q.learn([b,1-b,b],a,float(a==b))
        self.assertEqual(comparable(q),7)
        self.assertFalse(side(q,0,1,1))
        self.assertTrue(side(q,0,2,1))
        q.learn([0,0,0],0,1.)
        self.assertEqual(q.equivalent(0),5)
        self.assertEqual(q.equivalent(1),2)
        self.assertIsNot(q.rows[0][0],q.rows[1][1])

    def test_common(self):
        for area in ("later","local"):
            w,u=(Union("unit",area,-2,"opposite",l) for l in ("keep","change"))
            self.assertEqual(w.data,u.data)
            for b,shop,bits,_,_,_ in w.data:
                a,d,e=bits
                if shop!=2 or b<w.cut:
                    if shop!=1:
                        self.assertEqual(a,d)
                    if shop!=0:
                        self.assertEqual(a,e)
            q,r=[g.external("t",{"t":Toggle}) for g in (w,u)]
            self.assertEqual(w.paid,u.paid)
            self.assertEqual(q["tapes"][2],r["tapes"][2])
            self.assertEqual(q["tapes"][1][:2*w.paid],r["tapes"][1][:2*w.paid])
            self.assertEqual(q["score"]["first"]+r["score"]["first"],100)
            self.assertEqual(q["score"]["correct8"],50)
            self.assertEqual(w.external("t",{},q["tapes"])["score"],q["score"])

    def test_replay(self):
        w=Union("test", "later",-1,"same","keep")
        w.data=w.data[:26]+w.data[24*w.cut:24*w.cut+24]
        for cls in (Concord,Parallel,Totals,Ballot,SharedAnswer,PrivateBallot):
            r=w.external("x",{"x":cls})
            self.assertEqual(w.external("x",{},r["tapes"])["score"],r["score"])
            u=0
            r["tapes"][2][u]="Z"
            with self.assertRaises(ValueError):
                w.external("x",{},r["tapes"])
