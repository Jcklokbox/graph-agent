"""Blind split search on synthetic interaction rows, no real calendars."""
from unittest import TestCase

from transfer.contradiction import prediction
from transfer.forkprice import Fork,stump
from transfer.joint import Term
from transfer.switchboard import CASES,source,edited


class SplitTest(TestCase):
    def test_truth(self):
        for law in ("same","positive","negative"):
            x="".join(str(int((p*source(law,k,u,c) if b else p)>0)) for b,p,k,u,c in CASES)
            scores=edited(x,law,1)
            self.assertEqual(set(scores)-{"false","flips"},{"pairs","clash","edits","sole"})
            self.assertEqual((scores["false"],scores["flips"]),(0,0 if law=="same" else 100))
            self.assertEqual((scores["pairs"],scores["clash"],scores["edits"],scores["sole"]),(100,)*4)

    def test_fit(self):
        import numpy as np
        x=np.random.default_rng(5).choice((-1.,1.),(1040,7))
        a=x[:,6]
        q=Term(0.,.23,3,0,1,1,3,-1,.23)
        w=Term(0.,-.2,11,2,3,-1,1,1,-.2)
        def money(changed):
            v=prediction(w,x,a,1000)[-1]
            choose,u,s,orig=prediction(q,x,a,1000)
            use=np.where(choose&(u[:,4]>0),-.23*s*u[:,5],orig)
            return v+.5+(use if changed else orig)
        for fit in (True,False):
            pair=(q,w)
            self.assertEqual(stump((x,a,money(False)),pair,6,fit),pair)
            one,two=stump((x,a,money(True)),pair,6,fit)
            self.assertEqual(two,w)
            self.assertIsInstance(one,Fork)
            self.assertEqual((one.test,one.low[0],one.high[0]),(4,0,5))
            self.assertAlmostEqual(one.low[1],.23,delta=.01)
            self.assertAlmostEqual(one.high[1],-.23,delta=.01)
            for b,p,k,u,c in CASES:
                seen=(k,1,1,-1 if b else 1,c,u)
                self.assertAlmostEqual(one.quote(seen),.23*(-u if b and c>0 else k),delta=.01)
