from math import log
from unittest import TestCase

from transfer.settlements import Settlements
from transfer.lagbook import Link


class Paid(TestCase):
    def test_wait(self):
        q=Link(4.,.25,2,0,1,-1)
        s=Settlements(3,4)
        s.issue([q],(1,-1),1,.5)
        s.settle(1)
        s.settle(1)
        self.assertEqual(list(s.recent),[0.,0.])
        s.settle(1)
        self.assertEqual(s.recent[-1],.25-2*.75/16)
        s.issue([q],(1,1),1,0.)
        for _ in range(4):
            s.settle(0)
        self.assertEqual(sum(s.recent),0.)

    def test_collision(self):
        s=Settlements(4,4)
        far=Link(4.,.25,2,0,0,0)
        near=Link(4.,.25,1,0,0,0)
        s.issue([far],(1,),1,0.)
        s.settle(1)
        s.issue([near],(-1,),-1,0.)
        s.settle(1)
        self.assertFalse(s.earned())
        s.settle(1)
        self.assertEqual(s.recent[-1],.75)
        self.assertTrue(s.earned())
        s.issue([near],(1,),1,0.)
        s.settle(1)
        s.settle(0)
        self.assertFalse(s.earned())
