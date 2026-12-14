from itertools import product
from statistics import fmean
import unittest

from transfer.bargain import Bargain,FORK,future,price
from transfer.forecast import Forecast,Average,best
from transfer.lagbook import Link


class Mini(Bargain):
    count=512


class Check(unittest.TestCase):
    def test_price(self):
        for g,h in product((0,1),repeat=2):
            pay=[abs(price(s,t,g,h)) for s,t in product((-1,1),repeat=2)]
            self.assertEqual(fmean(pay),future(g,h))
        for task,law in product(("inverted","straight"),("carry","trick")):
            w=Mini("toy","short",8,task,law)
            for signs,s,p,q in FORK[24:]:
                def total(a):
                    return a*price(s,-s,1,1)+future(w.sign*p==a,q)
                m=w.wants(s,p,q)
                self.assertGreater(total(m),total(-m))
                self.assertEqual(total(m)-total(-m),8 if q else (13 if s==w.sign*p else 29))

    def test_coupling(self):
        for task,law in product(("inverted","straight"),("carry","trick")):
            w=Mini("toy","long",-3,task,law)
            state=w.start
            for i in range(w.count):
                if i in w.events:
                    self.assertEqual((state[0],state[4]),(1,1))
                    for a,b in product((-1,1),repeat=2):
                        two=w.advance(i+1,b,w.advance(i,a,state))
                        self.assertEqual(two[0],int(a==w.sign*w.stream[i][0][2]))
                        self.assertEqual(two[4],w.queue[i])
                state=w.advance(i,1,state)

    def test_competition(self):
        # Two learned quotes, one competes with the other. No orientation supplied.
        links=(Link(10,.21,3,0,2,1),Link(11,.25,11,1,3,-1))
        columns=(0,1,2,3)
        for g,h in product((-1,1),repeat=2):
            self.assertAlmostEqual(best(links,columns,(None,None,g,h)),future(g>0,h<0)/100)
        for cls in (Forecast,Average):
            a=cls(5,2,4)
            a.links=links
            a.columns=columns
            for h in (-1,1):
                gain=a.difference((None,None,1,h),(None,None,-1,h))
                self.assertAlmostEqual(gain,(.21 if h>0 else 0.) if cls is Forecast else .105)
            self.assertEqual(a.difference((None,None,1,-1),(None,None,None,-1)),0.)

    def test_settlement(self):
        for learner in (Forecast,Average):
            w=Mini("test","long",-12,"inverted","trick")
            data=w.external("x",{"x":learner})
            self.assertEqual(w.external("x",{},data["tapes"])["score"],data["score"])
            self.assertEqual(data["score"]["probe_moves"],32)
