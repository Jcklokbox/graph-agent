from random import Random
from unittest import TestCase

from transfer.forkprice import Fork
from transfer.frontier import Frontier
from transfer.nearmap import NearMap


class FrontierTests(TestCase):
    def test_same_online_actions(self):
        v=Frontier(5,2,0,14)
        reference=NearMap(5,2,0,14)
        rng=Random(7)
        for j in range(265):
            x=(.5 if not j else rng.randrange(2),*(rng.randrange(2) for _ in range(4)))
            if j:
                reference.learn(x)
            self.assertEqual(v(x),reference.step(x))
            self.assertEqual(v.decision(),v.decision())
            self.assertEqual(v.decision()["tick"],j+1)
        self.assertIsNotNone(v.short)
        v.learn(x)
        self.assertIsNone(v.pending)
        with self.assertRaises(ValueError):
            v.decision()

    def test_readable_branch(self):
        v=Frontier(5,2,1)
        v.links=(Fork(1.,.24,3,0,1,1,2,1,.24,3,(0,.24),(1,-.24)),)
        v((1,.5,1,1,1))
        self.assertEqual(v.decision()["terms"][0]["next"],None)
        f=(1,-1,1,1)
        g=(1,1,1,-1)
        v.forecast=((f,g),(g,g))
        term=v.decision()["terms"][0]
        self.assertEqual(term["switch"],4)
        self.assertEqual(term["next"],{"long":[0,1],"used":[0,0]})
        self.assertEqual(term["partner"],"sensor[3]=1")
        self.assertEqual(term["cases"][1],dict(reading="sensor[2] at now",coefficient=-.24))
