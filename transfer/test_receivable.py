import unittest

from transfer.receivable import Escrow,Invoice,PrivateInvoice,CopyInvoice,Longer,Clerk,PrivateClerk
from transfer.union import Union


class Roll(unittest.TestCase):
    def test_maturity(self):
        # Bills in the first 63 positions survive even after a long return.
        # The 64th is not a candidate; multiple appearances keep the first.
        for d in (63,64,65,70,193):
            g=Escrow(4,2,3,7)
            def pref(i):
                if i==0:
                    return (0,)
                if i==63:
                    return (1,)
                if i==64:
                    return (2,)
                return (3,)
            for j in range(d):
                k=pref(j)
                g.record(k,0,j/200,g.open(k)[1])
            page,_=g.open((0,))
            self.assertEqual((1,) in page.ledger,d>63)
            self.assertNotIn((2,),page.ledger)
            self.assertAlmostEqual(page.ledger[(3,)].trial.pooled.gross,.5+.005)
            self.assertNotIn((0,),g.outstanding)

    def test_stale(self):
        g=Escrow(4,2,3,7)
        for j in range(100):
            key=(j%4,)
            g.record(key,0,.5,g.open(key)[1])
        self.assertFalse(g.outstanding)

    def test_short(self):
        w=Union("synthetic","later",-5,"opposite","keep")
        w.data=w.data[:55]+w.data[24*w.cut:24*w.cut+36]
        for learner in (Invoice,PrivateInvoice,CopyInvoice,Longer,Clerk,PrivateClerk):
            row=w.external("x",{"x":learner})
            self.assertEqual(w.external("x",{},row["tapes"])["score"],row["score"])
