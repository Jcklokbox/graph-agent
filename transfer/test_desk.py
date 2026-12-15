from random import Random
from unittest import TestCase
from transfer.desk import Window,Teller


class Rivals(TestCase):
    def test_behaviour(self):
        for cls in (Window,Teller):
            actor=cls(4,2,0,31)
            stream=Random(12)
            prior=[]
            for i in range(512):
                bit=stream.randrange(2)
                a=actor.step((.5,bit,stream.randrange(2),stream.randrange(2)))
                prior.append(int(a==bit))
                actor.learn((prior[i-4] if i>=4 else 0,0,1,1))
                self.assertLessEqual(len(actor.loans)+len(actor.links),2)
                if cls is Window:
                    self.assertFalse(actor.saved)
                else:
                    self.assertFalse(actor.map.edges)
                    self.assertFalse(actor.offers)
            self.assertGreater(sum(prior[-128:]),85)
