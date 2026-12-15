"""Synthetic conditional contradiction with real lags and an independent control."""
from itertools import product
from unittest import TestCase

from transfer.contradiction import local,prediction,rewrite
from transfer.joint import Term


class LocalTest(TestCase):
    def test_prediction(self):
        import numpy as np
        q=Term(0,.14,1,0,1,1,3,-1,.14)
        u=np.array(list(product((-1,1),repeat=5)))
        a=u[:,4]
        for first in (q,rewrite(q,2,-1),rewrite(q,0,-1)):
            _,_,_,v=prediction(first,u,a,30)
            for actual,expected in zip(v,[t*first.quote(x) for x,t in zip(u[1:-1],a[1:-1])],strict=True):
                self.assertEqual(actual,expected)

    def test_adapt(self):
        import numpy as np
        x=np.random.default_rng(7).choice((-1.,1.),(800,6))
        a=x[:,5]
        g=Term(0,.2,2,0,1,1,3,1,.2)
        h=Term(0,.24,8,2,3,1,1,1,.24)
        orig=(g,h)
        changed=(rewrite(g,4,-1),h)
        def paid(pair):
            return .5+sum(prediction(q,x,a,780)[-1] for q in pair)
        old,new=paid(orig),paid(changed)
        self.assertEqual(local((x,a,old),orig,5),orig)
        self.assertEqual(local((x,a,new),changed,5),changed)
        for u,v in ((orig,changed),(changed,orig)):
            bills=paid(u)
            bills[-300:]=paid(v)[-300:]
            self.assertEqual(local((x,a,bills),u,5),v)
            self.assertEqual(local((x,a,bills),u[::-1],5),v[::-1])
