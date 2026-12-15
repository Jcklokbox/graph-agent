from unittest import TestCase
from dataclasses import replace
from transfer.reroute import Reroute,substitute
from transfer.lagbook import Link


class Replacement(TestCase):
    def test_matching(self):
        a=Link(21.,.25,3,0,2,1)
        b=replace(a,price=-.4,column=1,strength=4.)
        for q in (a,replace(b,lag=4),replace(b,column=5),replace(b,gate=1),replace(b,polarity=-1)):
            self.assertIsNone(substitute(a,(q,),4))
        c=substitute(a,(b,),4)
        self.assertEqual(c,replace(b,price=-.25))
        actor=Reroute(5,2,2)
        actor.changes=((a,c),)
        self.assertEqual(actor.alter((1,1,1,1),False),-.5)
        self.assertEqual(actor.alter((1,1,1,1),True),-.25)
        self.assertEqual(actor.alter((1,1,-1,1),False),0)
        self.assertEqual(actor.alter((1,-1,1,1),False),0)
        self.assertEqual(actor.alter((1,0,1,1),False),0)
