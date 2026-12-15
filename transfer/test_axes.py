from random import Random
from unittest import TestCase

from transfer.axes import FixedSearch,columns,read
from transfer.contradiction import prediction
from transfer.forkprice import Fork
from transfer.joint import Term
from transfer.nearmap import NearMap
from transfer.overlay import consider


class AxesTests(TestCase):
    def test_independent_constraints(self):
        import numpy as np
        x=np.random.default_rng(5).choice((-1.,1.),(1040,7))
        a=x[:,6]
        q=Term(0.,.23,3,0,1,1,3,-1,.23)
        w=Term(0.,-.2,11,2,3,-1,1,1,-.2)
        v=prediction(w,x,a,1000)[-1]
        choose,u,s,orig=prediction(q,x,a,1000)
        money=.5+v+np.where(choose&(u[:,4]>0),-.23*s*u[:,5],orig)
        args=(x,a,money),(q,w),6,True
        def exact(ports,**kw):
            p,_=consider(*args,ports,**kw)
            return isinstance(p,Fork) and (p.test,p.low,p.high)==(4,(0,.23),(5,-.23))
        self.assertTrue(exact([4,5]))
        self.assertFalse(exact([4],free_tests=True))
        self.assertTrue(exact([4],free_ids=True))
        self.assertTrue(exact([5],free_tests=True))
        self.assertFalse(exact([5],free_ids=True))
        self.assertEqual(consider(*args,[],free_tests=True,free_ids=True),(q,w))
        self.assertTrue(exact([2],budget_only=True))

    def test_same_coin(self):
        class Snap(NearMap):
            bank=FixedSearch
        q=Snap(6,2,1,15)
        original=NearMap(6,2,1,15)
        rng=Random(14)
        for i in range(268):
            x=tuple(rng.randrange(2) for j in range(6))
            if i:
                q.learn(x)
                original.learn(x)
            self.assertEqual(q.columns,columns(q.links))
            if i>=128:
                for links in q.ledger.copies[::-1]:
                    proposed=read(q,x,links)
            self.assertEqual(q.step(x),original.step(x))
            self.assertEqual(q.pending,original.pending)
            if i>=128:
                self.assertEqual((int(q.pending[1]>0),q.pending),proposed)
