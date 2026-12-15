from itertools import product
import unittest

from transfer.exchange import Exchange,PLAN
from transfer.mail import FORK


class Coin:
    def __init__(self,d,n,v,seed):
        self.pos=0
    def learn(self,y):
        pass
    def step(self,x):
        self.pos+=1
        return self.pos%2


class Check(unittest.TestCase):
    def test_ties(self):
        for task,law in product(PLAN["tasks"],PLAN["laws"]):
            w=Exchange("artificial","short",-2,task,law)
            for i,(s,t,p,q) in product((w.cut,w.pivot-1,w.pivot,w.pivot+1),FORK):
                a,b=w.prices(i)
                u,v=w.prices(i+2)
                def bid(cmd):
                    return cmd*(a*s+b*t)+sum(abs(u*z*(cmd==w.sign*p)+v*q) for z in (-1,1))/2
                goal=w.value(i,s,t,p,q)
                self.assertGreater(bid(goal),bid(-goal))

    def test_twins(self):
        for area,law in product(PLAN["areas"],PLAN["laws"]):
            for early,late in (("low","raised"),("high","cut")):
                x,y=(Exchange("artificial",area,-4,t,law) for t in (early,late))
                self.assertEqual(x.stream,y.stream)
                self.assertEqual(x.events,y.events)
                self.assertEqual(x.targets,y.targets)
                u,v=(w.external("c",{"c":Coin}) for w in (x,y))
                self.assertEqual(set(u["score"]),set(PLAN["fields"])|{"turns"})
                j=x.pivot+min(x.delays)
                self.assertEqual(u["tapes"][1][:j],v["tapes"][1][:j])
                self.assertNotEqual(u["tapes"][1][j:],v["tapes"][1][j:])
                self.assertEqual(u,x.external("c",{},u["tapes"]))
                self.assertNotEqual(x.prices(x.pivot),y.prices(y.pivot))
