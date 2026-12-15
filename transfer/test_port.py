from random import Random
from unittest import TestCase

from transfer.cleared import Cleared
from transfer.duet import Duet,Purse
from transfer.retarget import Retarget
from transfer.study import PLANS


class Horizon(TestCase):
    def test_no_early_delayed_choice(self):
        seed=7
        random=Random(19)
        coin=Random(seed)
        for v in (0,3):
            actors=[cls(4,2,v,seed) for cls in (Retarget,Cleared,Duet,Purse)]
            coin.seed(seed)
            for j in range(128):
                row=[random.randrange(2) for _ in range(4)]
                if j:
                    for a in actors:
                        a.learn(row)
                self.assertFalse(any(a.links or a.loans for a in actors))
                base,relay,duet,purse=[a.step(row) for a in actors]
                self.assertEqual((base,base),(relay,duet))
                self.assertEqual(purse,int(coin.random()<.5))
        self.assertEqual(PLANS["port"]["methods"],("context","two","main","serial","retarget"))
