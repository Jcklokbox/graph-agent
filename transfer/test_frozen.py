from dataclasses import replace
from unittest import TestCase

from transfer.frozen import Audit,reference
from transfer.lagbook import Link
from transfer.reserve import Tab,signature
from transfer.tour import Tour,PLAN


class Tests(TestCase):
    def test_intervention(self):
        q=Link(99.,.15,5,0,1,-1)
        x=Audit(4,2,0,123)
        x.saved[signature(q)]=Tab(q,0,32)
        cell=x.saved[signature(q)]
        cell.days.extend([(-.25,1)]*32)
        before=x.price()
        self.assertEqual(len(before),1)
        self.assertLess(before[0].price,0)
        x.preserve=True
        self.assertEqual(x.price(),(replace(before[0],price=-before[0].price),))
        x.links=(q,)
        self.assertEqual(x.price(),())

    def test_observer(self):
        from transfer.station import Archive
        w=Tour(PLAN["namespace"],"short",1,"narrow","carry").home
        t=Archive(12,16)
        state=w.start
        for i in range(512):
            x=w.sensor(i,state,0)
            raw=tuple(2*b-1 for b in (*x[:w.v],*x[w.v+1:]))
            address=t.address(raw)
            t.past.appendleft(raw)
            for k,v in enumerate((w.stream[i][0][0],w.targets[i])):
                (lag,col,g,p),sign=reference(w,k)
                self.assertEqual(lag,w.delays[k])
                self.assertEqual(address[g]==p,bool(state[k*4]))
                if address[col]:
                    self.assertEqual(sign*address[col],v)
            state=w.advance(i,-1,state)
