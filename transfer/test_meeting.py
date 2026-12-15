"""Small artificial checks, not benchmark lives."""
from unittest import TestCase
from collections import deque

from transfer.forecast import best
from transfer.lagbook import Link
from transfer.meeting import Meet,DirectMeet,CashOnly,Pair,signature


class JointTest(TestCase):
    def setUp(self):
        self.a=Link(20,.25,0,0,1,1)
        self.b=Link(19,.30,2,2,3,1)
        self.x=(1,1,1,1,.5)

    def build(self,cls=Meet):
        u=cls(5,2,4)
        u.links=self.a,self.b
        u.columns=(0,1,2,3)
        return u

    def test_settle(self):
        u=self.build()
        u.step(self.x)
        k=signature(self.a,self.b)
        l=signature(self.b,self.a)
        self.assertEqual(u.pairs,{})
        u.learn(self.x)
        self.assertEqual(list(u.pairs),[k])
        u.links=()
        for _ in range(2):
            u.step(self.x)
            u.learn(self.x)
        self.assertEqual(list(u.pairs),[k,l])
        self.assertEqual(list(u.pairs[l]),[(0.,1-.75**2)])

    def test_menu(self):
        links=Pair(self.a,self.b),self.b
        self.assertAlmostEqual(best(links,(0,1,2,3),(1,1,1,1)),.05)
        self.assertAlmostEqual(best(links,(0,1,2,3),(1,1,-1,1)),.55)
        self.assertAlmostEqual(best(links,(0,1,2,3),(1,1,1,-1)),.25)

    def test_override(self):
        for cls in (Meet,DirectMeet,CashOnly):
            u=self.build(cls)
            u.pairs[signature(*u.links)]=deque([(-.5,1.)]*20)
            u.cache['unused']=11
            u.step(self.x)
            self.assertEqual(u.active,(True,False))
            self.assertNotIn('unused',u.cache)
            self.assertIs(u.links[0],self.a)
            self.assertEqual(u.due[0][0][-1],1 if cls is DirectMeet else 1-.75**2)

    def test_single(self):
        u=self.build()
        u.step((1,1,1,0,.5))
        self.assertFalse(any(u.due))
