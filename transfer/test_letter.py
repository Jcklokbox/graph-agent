from random import Random
import unittest

from transfer.letter import Sift,Read,Brief,Cheerful,Untaxed,Timed,Letters,Raw
from transfer.meter import metered
from transfer.postmark import Postmark


class Check(unittest.TestCase):
    def test_price(self):
        bank=Letters(3)
        stream=Random(61)
        for j in range(128):
            word=tuple(stream.choice((-1,1)) for k in range(3))
            bank.quotes(word)
            a=stream.randrange(2)
            bank.pay(a,.80 if a==(word[1]>0) else .20)
        price=bank.quotes((-1,1,-1))
        self.assertTrue(price.active)
        self.assertAlmostEqual(price.diff,.3*128/129)
        with self.assertRaises(ValueError):
            bank.quotes((-1,1,-1))
        bank.pay(0,.5)
        other=bank.quotes((1,-1,1))
        self.assertAlmostEqual(other.diff,-.3*127/129)

    def test_passive_with_one_arm(self):
        guard=Letters(3)
        loose=Raw(3)
        rng=Random(47)
        # The price of the other arm is unknown.
        for j in range(128):
            word=tuple(rng.choice((-1,1)) for k in range(3))
            for x in (guard,loose):
                x.quotes(word)
                x.pay(1,int(word[2]>0))
        self.assertIsNone(guard.quotes((1,1,1)))
        self.assertIsNotNone(loose.quotes((1,1,1)))

    def test_limits(self):
        b=Letters(2)
        gen=Random(171)
        for j in range(170):
            b.quotes((1,1))
            b.pay(1,gen.random())
        self.assertLessEqual(len(b.adjust),128)
        self.assertTrue(all(z.bit_length()<=128 for z in b.adjust.values()))
        self.assertTrue(all(z.bit_length()<=128 for z in b.ones+b.seen))
        self.assertIsNone(b.quotes((1,1)))

    def test_shadow(self):
        for cls in (Sift,Read,Brief,Cheerful,Untaxed,Timed):
            w=Postmark("toy","toy",-3,"blink","stamp")
            x=w.external("m",{"m":cls})
            if cls is not Brief:
                self.assertEqual(metered(w,"m",cls)["tapes"],x["tapes"])
            self.assertEqual(w.external("m",{},x["tapes"])["score"],x["score"])
