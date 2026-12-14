import unittest

from transfer.induct import DirectOrder,Offers,Induct,Dictate,ReuseQuestion


class OfferTests(unittest.TestCase):
    def test_real_settlements_only(self):
        for cls in (DirectOrder,Induct,ReuseQuestion,Dictate):
            p=cls(3,3,2)
            x=(1,0,.5)
            for t in range(204):
                p.step(x)
                y=(t%2,(t//2)%2,(t%4)*.25)
                p.learn(y)
                self.assertEqual(sum(len(page.paid) for page in p.pages.values()),t)
                x=y

    def model(self,cls):
        p=cls(3,2,2)
        d=Offers(2,1)
        # Uniform exploration on a real two-sided effect.
        for t in range(20):
            for b in (True,False):
                for a in (0,1):
                    d.observe([b],a,1.*(a==b),.5)
        p.pages[0]=d
        r=p.pages[1]=Offers(2,1)
        return p,r

    def test_hold_back_then_test_the_donor(self):
        p,r=self.model(Induct)
        self.assertEqual(p.consult(r,[True]),(None,None))
        for a in (0,1):
            r.observe([False],a,.3,1-a)
        self.assertEqual(p.consult(r,[True]),(1,0))
        self.assertEqual(p.consult(r,[False]),(None,None))
        r.observe([True],1,.3,.05)
        self.assertEqual(p.consult(r,[True]),(None,0))

    def test_controls_on_same_history(self):
        for cls,answer in ((DirectOrder,(None,None)),(Dictate,(1,0)),
                           (ReuseQuestion,(None,0)),(Induct,(1,0))):
            p,r=self.model(cls)
            for a in (0,1):
                r.observe([False],a,.35,1-a)
            self.assertEqual(p.consult(r,[True]),answer)
