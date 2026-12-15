"""Crossing a display seam without a dummy payment or new command."""
from copy import deepcopy
from random import Random
from unittest import TestCase

from transfer.blend import Priority,Insist
from transfer.rekey import Serial
from transfer.splice import Face,Join


class Record:
    def __init__(self):
        self.log=[]

    def step(self,x):
        self.log.append(("step",x))
        return 0

    def learn(self,y):
        self.log.append(("learn",y))


class SpliceTest(TestCase):
    def test_seam(self):
        target=Record()
        c=Join(target,1)
        f=Face(c,"fixture")
        f.step((0,0,1,.5))
        f.learn((1,1,1,1))
        r=(1,.5,*([0]*12))
        c.step(r)
        probe=deepcopy(c)
        probe.learn((0,0,*([1]*12)))
        probe.step((0,0,*([1]*12)))
        self.assertEqual(len(target.log),3)
        self.assertEqual(target.log[0][1][1],.5)
        self.assertEqual(target.log[1],("learn",(1,1,*([0]*12))))
        self.assertEqual(target.log[1][1],target.log[2][1])
        self.assertEqual(probe.actor.log[-2][1],(0,0,*([1]*12)))
        with self.assertRaises(ValueError):
            c.step(r)
        with self.assertRaises(ValueError):
            c.finish()

    def test_first(self):
        rng=Random(76)
        roster=[kind(14,2,7,17) for kind in (Serial,Priority,Insist)]
        x=tuple(rng.randrange(2) for _ in range(14))
        for _ in range(128):
            actions={a.step(x) for a in roster}
            self.assertEqual(len(actions),1)
            x=tuple(rng.randrange(2) for _ in range(14))
            for a in roster:
                a.learn(x)
        for a in roster[1:]:
            self.assertEqual(a.steps,128)
