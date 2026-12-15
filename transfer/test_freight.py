from math import log
from random import Random
import unittest

from transfer.freight import Freight,Plain,Toll,Unchecked,notices
from transfer.meter import metered
from transfer.postmark import Postmark
from transfer.rekey import Serial
from transfer.station import Archive


class Test(unittest.TestCase):
    def test_scalar(self):
        hist=Archive(4,16)
        stream=Random(8)
        rows=[]
        for j in range(128):
            word=tuple(stream.choice((-1,1)) for k in range(4))
            address=hist.address(word)
            hist.past.appendleft(word)
            a=stream.choice((-1,1))
            r=.9 if a==address[2] else .1
            rows.append((bytes(1+x for x in address),a-.75,.4375,r))
        for full in (True,False):
            offers=notices(rows,4,full)
            expected={}
            size=len(address)
            cost=log(size*(9 if full else 1))
            for i in range(size):
                for k,b in [(0,0)]+[(k,b) for k in range(4) for b in (-1,1)]:
                    trials=[(x[i]-1,1 if u>0 else -1,2*r-1) for x,u,_,r in rows
                            if x[i]!=1 and (not b or x[k]==1+b)]
                    amount=sum(z*a*r for z,a,r in trials)
                    price=amount/(2*(1+len(trials)))
                    baseline=max(sum(a*r for z,a,r in trials)**2,
                                 sum(r for z,a,r in trials)**2,sum(z*r for z,a,r in trials)**2)
                    power=(amount**2-baseline)/(2*(1+len(trials)))-cost
                    if power>0:
                        expected[i,k,b]=(power,price)
            self.assertTrue(expected)
            self.assertEqual(len(offers),len(expected))
            for link in offers:
                score,price=expected.pop((link.column,link.gate,link.polarity))
                self.assertEqual(link.lag,0)
                self.assertAlmostEqual(score,link.strength)
                self.assertAlmostEqual(price,link.price)

    def test_passive(self):
        g=Random(4)
        signals=[(g.randrange(2),g.randrange(2)) for _ in range(128)]
        rows=[(bytes(2*z for z in x),1,1,x[0]) for x in signals]
        self.assertEqual(notices(rows,2),())

    def test_link_to_serial(self):
        simple=Serial(5,2,1,seed=33)
        joined=Plain(5,2,1,seed=33)
        g=Random(9)
        for t in range(128):
            x=(g.randrange(2),.5,0,1,1)
            a=joined.step(x)
            self.assertEqual(a,simple.step(x))
            y=(0,g.choice((.15,1.,.70)),1,0,1)
            simple.learn(y)
            joined.learn(y)

    def test_notice_and_payment(self):
        for cls in (Freight,Plain,Toll,Unchecked):
            g=Random(524)
            actor=cls(5,2,2,77)
            with self.assertRaises(ValueError):
                actor.learn((1,1,.5,1,1))
            with self.assertRaises(ValueError):
                actor.step((1,1,0,0))
            used=correct=0
            for t in range(400):
                x=(g.randrange(2),g.randrange(2),0,g.randrange(2),g.randrange(2))
                a=actor.step(x)
                z=actor.last_decision
                self.assertEqual(a,z.action)
                self.assertIn("Command "+str(a),z.explain())
                used+=z.basis=="letter"
                correct+=t>=200 and a==x[1]
                self.assertEqual((z.total>0)-(z.total<0),(z.mean>0)-(z.mean<0))
                with self.assertRaises(ValueError):
                    actor.step(x)
                with self.assertRaises(ValueError):
                    actor.learn((0,1,1.5,1,0))
                actor.learn((0.,1.,int(a==x[1]),1.,0.))
            self.assertEqual(len(actor.ledger.rows),400)
            self.assertGreater(correct,180)
            if cls is Plain:
                self.assertEqual(used,0)
            else:
                self.assertGreater(used,0)

    def test_open_count(self):
        w=Postmark("toy","toy",77,"blink","stamp")
        original=w.external("m",{"m":Freight})
        again=metered(w,"m",Freight)
        self.assertEqual(again["tapes"],original["tapes"])
        self.assertEqual(again["score"],w.external("m",{},again["tapes"])["score"])

    def test_priorities(self):
        from transfer.freight import Express,Recurrent,Link,Quote
        from unittest.mock import patch
        for present in (False,True):
            for cls in Freight,Express,Recurrent:
                model=cls(5,2,1,seed=72)
                model.offers=(Link(10.,.1,0,0,0,0),)
                model.links=(Link(12.,-.2,3,0,0,0),)
                with patch.object(model.book,"quote",return_value=Quote((.4,.6),"ordinary",0.,present)):
                    model.step((1,.5,0,0,0))
                d=model.last_decision
                self.assertEqual(d.basis,"letter")
                override=cls is Express or (cls is Recurrent and present)
                self.assertEqual(d.delayed,0 if override else -.2)
                self.assertEqual(d.mean,.96 if override else -.96)
                self.assertEqual(model.slow_mean,-.75)
