from unittest import TestCase
from unittest.mock import patch

from transfer.debate import Ballot,Debate,Nominal
from transfer.harbor import Harbor,PLAN
from transfer.lagbook import Link


class Fixed:
    def __init__(self,*a):
        self.t=0

    def step(self,x):
        self.t+=1
        return self.t%2

    def learn(self,y):
        pass


class Questions(TestCase):
    def test_alternatives(self):
        b=Ballot()
        q=Link(20.,.25,3,0,1,-1)
        b.admit({0,2},.001)
        self.assertIs(b.recommendation(q),q)
        for _ in range(4):
            b.settle({(0,1):-.25,(0,-1):.25,(2,1):.25,(2,-1):-.25},1)
            b.settle({(0,1):.25,(0,-1):-.25,(2,1):.25,(2,-1):-.25},1)
        self.assertAlmostEqual(sum(b.weights.values()),1.)
        o=b.recommendation(q)
        self.assertEqual((o.column,o.gate,o.price,o.polarity),(2,1,.25,-1))
        b.admit({0},.001)
        self.assertIs(b.recommendation(q),q)

    def test_bill_clock(self):
        changes=[]
        for cls in (Debate,Nominal):
            actor=cls(4,2,2,1)
            actor.links=(Link(3.,.25,2,0,0,0),)
            x=(1,1,1,1)
            for j in range(3):
                actor.step(x)
                item=next(iter(actor.votes.values()))
                self.assertEqual(item.weights[(0,1)],.5)
                actor.learn(x)
            changes.append(item.weights[(0,1)])
        self.assertTrue(.5<changes[0]<changes[1]<1.)

    def test_repricing(self):
        w=Harbor(PLAN["namespace"],"long",0,"silent","carry")
        r=w.external("fixed",{"fixed":Fixed})
        self.assertEqual(r,w.external("fixed",{},r["tapes"]))
        a,b=r["tapes"]
        with self.assertRaises(ValueError):
            w.external("fixed",{},[a,str(1-int(b[0]))+b[1:]])
